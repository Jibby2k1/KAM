"""Resume exact native Llama suffixes and differentiate a frozen FP32 shadow."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


SHADOW_IMPLEMENTATION = "kam_efficient_fp32_causal_v1"
REPLAY_KEYS = {"attention_mask", "position_embeddings", "position_ids", "past_key_values", "use_cache"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_words(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


@dataclass(frozen=True)
class Boundary:
    stock: torch.Tensor
    kwargs: dict
    target_start: int
    target: torch.Tensor


class BoundaryStop(Exception):
    """Sentinel at the first unexecuted decoder layer."""


def take_boundary(model, stack, mixed, prompt, target, *, first_suffix, device="cuda"):
    """Capture the input to the suffix through the registered unedited prefix."""
    require(not model.training and type(first_suffix) is int
            and 0 < first_suffix < len(model.model.layers) and prompt and target, "registered stock-only case required")
    combined = torch.tensor([list(prompt) + list(target)[:-1]], dtype=torch.long, device=device)
    mask = torch.ones_like(combined, dtype=torch.bool)
    positions = (mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    target_words = torch.tensor(target, dtype=torch.long, device=device)
    stop = BoundaryStop()
    captured = []

    def hold(_module, args, kwargs):
        require(not captured and len(args) == 1 and type(args[0]) is torch.Tensor
                and args[0].dtype == torch.bfloat16 and args[0].shape[:2] == combined.shape,
                "native suffix ABI or boundary precision changed")
        require(set(kwargs) == REPLAY_KEYS and kwargs["past_key_values"] is None
                and kwargs["use_cache"] is False and kwargs["attention_mask"] is None
                and same_words(kwargs["position_ids"], positions), "the causal stock input is not the registered unpadded case")
        cosine, sine = kwargs["position_embeddings"]
        require(cosine.dtype == sine.dtype == torch.bfloat16 and cosine.shape == sine.shape
                and cosine.shape[:2] == combined.shape, "native rotary state cannot be replayed")
        captured.append((args[0], dict(kwargs)))
        raise stop

    suffix = model.model.layers[first_suffix]
    require(not suffix._forward_pre_hooks and not suffix._forward_hooks, "the native suffix must be unmodified")
    handle = suffix.register_forward_pre_hook(hold, with_kwargs=True)
    stack.reset()
    try:
        stack.context(mask, False)
        with torch.inference_mode(), mixed():
            try:
                model.model(input_ids=combined, attention_mask=mask, position_ids=positions,
                            past_key_values=None, use_cache=False)
            except BoundaryStop as caught:
                require(caught is stop, "unexpected interruption during the native prefix")
                caught.__traceback__ = None
            else:
                raise ValueError("native prefix passed the registered cut")
    finally:
        handle.remove()
        stack.reset()
    require(len(captured) == 1, "missing unique native suffix input")
    hidden, kwargs = captured[0]
    kwargs["position_embeddings"] = tuple(tensor.detach().clone() for tensor in kwargs["position_embeddings"])
    return Boundary(hidden.detach().clone(), kwargs, len(prompt) - 1, target_words)


def edit_rows(stock, positions, words):
    require(stock.ndim == 3 and stock.size(0) == 1 and stock.dtype == torch.bfloat16
            and type(positions) in (tuple, list) and bool(positions)
            and sorted(set(positions)) == list(positions) and 0 <= positions[0] <= positions[-1] < stock.size(1)
            and words.dtype == torch.bfloat16 and words.shape == (len(positions), stock.size(2)),
            "the explicit native edit must use exact represented BF16 rows")
    index = torch.tensor(positions, dtype=torch.long, device=stock.device)
    replacement = words.to(device=stock.device, non_blocking=False).unsqueeze(0)
    issued = stock.index_copy(1, index, replacement)
    require(same_words(issued.index_select(1, index).cpu(), words.cpu().unsqueeze(0)),
            "loading the nominated source words changed them")
    before = 0
    for position in (*positions, stock.size(1)):
        if position > before:
            require(same_words(issued[:, before:position], stock[:, before:position]), "a complement word changed")
        before = position + 1
    return issued


@torch.inference_mode()
def native_words(model, mixed, first_suffix, boundary, stock=None):
    """Use the native layers, masks, RoPE words and scoring arithmetic verbatim."""
    hidden = boundary.stock if stock is None else stock
    require(hidden.dtype == torch.bfloat16 and hidden.shape == boundary.stock.shape, "bad native resume state")
    with mixed():
        for layer in model.model.layers[first_suffix:]:
            hidden = layer(hidden, **boundary.kwargs)
        normed = model.model.norm(hidden)
        logits = model.lm_head(normed[0, boundary.target_start:])
    require(logits.shape == (boundary.target.numel(), model.config.vocab_size) and torch.isfinite(logits).all(),
            "native answer score alignment differs")
    words = F.log_softmax(logits.float(), dim=-1).gather(1, boundary.target[:, None]).flatten()
    require(torch.isfinite(words).all(), "nonfinite native answer score")
    return words


def fp32_causal_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Equivalent causal SDPA with explicit grouped-KV repeat in the FP32 shadow."""
    require(attention_mask is None and dropout == 0.0 and module.is_causal is True
            and query.dtype == key.dtype == value.dtype == torch.float32 and query.ndim == 4
            and query.size(2) > 1 and query.size(2) == key.size(2) == value.size(2),
            "FP32 shadow requires the frozen unpadded causal Llama configuration")
    require(key.shape == value.shape and query.size(0) == key.size(0) and query.size(3) == key.size(3)
            and query.size(1) == key.size(1) * module.num_key_value_groups, "FP32 shadow GQA grouping changed")
    key = key.repeat_interleave(module.num_key_value_groups, dim=1)
    value = value.repeat_interleave(module.num_key_value_groups, dim=1)
    context = nullcontext()
    if query.device.type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        context = sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION])
    with context:
        output = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=True, scale=scaling)
    return output.transpose(1, 2).contiguous(), None


@contextmanager
def full_precision(device):
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)


class FrozenShadow:
    """The registered suffix promoted to FP32, with no changes to native weights."""

    def __init__(self, model, first_suffix, *, use_recomputation=True, attention_registration=None):
        if attention_registration is None:
            from transformers.models.llama.modeling_llama import ALL_ATTENTION_FUNCTIONS

            attention_registration = ALL_ATTENTION_FUNCTIONS
        attention_registration.register(SHADOW_IMPLEMENTATION, fp32_causal_attention)
        self.layers = deepcopy(model.model.layers[first_suffix:]).float().eval().requires_grad_(False)
        self.rope = deepcopy(model.model.rotary_emb).float().eval().requires_grad_(False)
        self.norm = deepcopy(model.model.norm).float().eval().requires_grad_(False)
        self.head = deepcopy(model.lm_head).float().eval().requires_grad_(False)
        self.recompute = use_recomputation
        for layer, native_layer in zip(self.layers, model.model.layers[first_suffix:], strict=True):
            config = layer.self_attn.config
            require(config is not native_layer.self_attn.config and native_layer.self_attn.config._attn_implementation == "sdpa",
                    "shadow attention registration must preserve the native configuration")
            config._attn_implementation = SHADOW_IMPLEMENTATION
        self.verify_frozen()

    def verify_frozen(self):
        require(all(p.dtype == torch.float32 and not p.requires_grad and p.grad is None
                    for module in (self.layers, self.rope, self.norm, self.head) for p in module.parameters()),
                "shadow weights, training flags or gradient slots changed")

    def score(self, boundary, fp32):
        require(fp32.dtype == torch.float32 and fp32.shape == boundary.stock.shape,
                "the shadow starts at the full lifted native BF16 sequence")
        kwargs = dict(boundary.kwargs)
        kwargs["position_embeddings"] = self.rope(fp32, position_ids=kwargs["position_ids"])
        require(all(word.dtype == torch.float32 for word in kwargs["position_embeddings"]),
                "FP32 rotary positions must be regenerated in full precision")
        hidden = fp32
        for layer in self.layers:
            if self.recompute and hidden.requires_grad:
                hidden = checkpoint(layer, hidden, use_reentrant=False, **kwargs)
            else:
                hidden = layer(hidden, **kwargs)
        logits = self.head(self.norm(hidden)[0, boundary.target_start:])
        require(logits.dtype == torch.float32 and logits.shape[0] == boundary.target.numel()
                and torch.isfinite(logits).all(), "shadow answer rows are not finite FP32 logits")
        scores = F.log_softmax(logits.double(), dim=-1).gather(1, boundary.target[:, None]).flatten()
        require(torch.isfinite(scores).all(), "nonfinite shadow answer score")
        return scores

    def score_native_state(self, boundary, stock=None):
        native_state = boundary.stock if stock is None else stock
        require(native_state.dtype == torch.bfloat16, "finite comparisons must use the same exact BF16 endpoints")
        with torch.no_grad(), full_precision(native_state.device):
            return self.score(boundary, native_state.float()).detach()

    def gradients(self, boundary, positions):
        require(not torch.is_inference_mode_enabled() and set(positions) == {"W", "C"}
                and not set(positions["W"]) & set(positions["C"]), "the source oracle requires two separate leaves")
        stock = boundary.stock.float().detach().clone()
        indices = {name: torch.tensor(positions[name], dtype=torch.long, device=stock.device) for name in ("W", "C")}
        with torch.enable_grad(), full_precision(stock.device):
            banks = {key: stock.index_select(1, index).requires_grad_(True) for key, index in indices.items()}
            assembled = stock.index_copy(1, indices["W"], banks["W"]).index_copy(1, indices["C"], banks["C"])
            require(same_words(assembled, stock), "tracked source leaves changed the unchanged complement")
            scores = self.score(boundary, assembled)
            gradients = torch.autograd.grad(scores.mean(), (banks["W"], banks["C"]), allow_unused=False)
        self.verify_frozen()
        require(all(grad.isfinite().all() and grad.dtype == torch.float32 for grad in gradients),
                "the source covectors are nonfinite or incorrectly represented")
        return scores.detach(), {key: grad.squeeze(0).detach().cpu() for key, grad in zip(("W", "C"), gradients, strict=True)}

    def central_difference(self, boundary, positions, direction, high_rms):
        """Rescale the two registered FP32 central differences to the high dose."""
        index = torch.tensor(positions, dtype=torch.long, device=boundary.stock.device)
        high = direction.to(device=index.device, dtype=torch.float32).unsqueeze(0)
        require(high.shape == (1, len(positions), boundary.stock.size(2))
                and high_rms > 0 and torch.isfinite(high).all(), "the canary requires a finite fixed source direction")
        norm = torch.linalg.vector_norm(high.double()) / len(positions) ** .5
        require(norm.isfinite() and norm.item() > 0, "zero or nonfinite canary direction")
        high = high * (high_rms / norm.item())
        with torch.no_grad(), full_precision(index.device):
            stock = boundary.stock.float()
            source = stock.index_select(1, index)
            finite = []
            for divisor in (32, 64):
                right = self.score(boundary, stock.index_copy(1, index, source + high / divisor)).mean()
                left = self.score(boundary, stock.index_copy(1, index, source - high / divisor)).mean()
                finite.append(float((right - left) * divisor / 2.0))
        return high.squeeze(0).detach().cpu(), tuple(finite)
