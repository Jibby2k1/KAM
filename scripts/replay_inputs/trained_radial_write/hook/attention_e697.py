"""Stock capture and signed head-0 pre-projection edits in archived eager KAM."""

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode


def same_bits(left: Tensor, right: Tensor) -> bool:
    return (left.shape == right.shape and left.dtype == right.dtype
            and left.device == right.device and bool(torch.equal(
                left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)
            )))


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, repr=False, eq=False)
class HeadCapture:
    stock_logits: Tensor
    query_positions: Tensor
    allowed: Tensor
    prepared_queries: Tensor
    prepared_keys: Tensor
    scores: Tensor
    probabilities: Tensor
    contracted_probabilities: Tensor
    values: Tensor
    contracted_values: Tensor
    head_write: Tensor
    pre_output_context: Tensor
    post_attention_residual: Tensor
    readout_input: Tensor
    metric: Tensor | None
    bandwidth: Tensor | None
    geometry: str
    autocast_bf16: bool
    contraction_traced: bool
    native_contraction_output_exact: bool | None
    stock_capture_exact: bool
    clone_noop_exact: bool
    pristine_removal_exact: bool
    _model: object
    _tokens: Tensor


@dataclass(frozen=True, repr=False, eq=False)
class HeadContinuation:
    logits: Tensor
    requested_delta: Tensor
    issued_head: Tensor
    realized_delta: Tensor
    pre_output_context: Tensor
    post_attention_residual: Tensor
    readout_input: Tensor
    exact_offband_context: bool
    exact_offrow_residual: bool
    exact_unchanged_rows: bool
    rounded_dtype: torch.dtype


@dataclass(frozen=True, repr=False, eq=False)
class LiftedScoreAudit:
    scores: Tensor
    key_energy: Tensor
    probabilities: Tensor
    max_score_error: Tensor
    max_anchored_error: Tensor
    max_probability_error: Tensor
    max_probability_l1_half: Tensor
    max_contracted_probability_l1_half: Tensor
    max_lifted_write_error: Tensor


class _TraceValueRead(TorchDispatchMode):
    """Read-only capture of actual post-autocast operands on the stock BF16 graph."""

    def __init__(self, positions, length, heads, width, expected_calls):
        super().__init__()
        batch = len(positions)
        self.positions = positions
        self.shapes = {
            ((batch, heads, length, length), (batch, heads, length, width)),
            ((batch * heads, length, length), (batch * heads, length, width)),
        }
        self.layout = (batch, heads, length, width)
        self.expected_calls = expected_calls
        self.calls = 0
        self.operands = None
        self.write = None

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        if (operation in (torch.ops.aten.matmul.default, torch.ops.aten.bmm.default)
                and (tuple(args[0].shape), tuple(args[1].shape)) in self.shapes):
            self.calls += 1
            if self.calls == self.expected_calls:
                batch, heads, length, width = self.layout
                b = torch.arange(batch, device=self.positions.device)
                weights = args[0].reshape(batch, heads, length, length)
                values = args[1].reshape(batch, heads, length, width)
                self.operands = (weights[b, 0, self.positions].clone(), values[:, 0].clone())
                result = operation(*args, **(kwargs or {}))
                self.write = result.reshape(batch, heads, length, width)[b, 0, self.positions].clone()
                return result
        return operation(*args, **(kwargs or {}))


def _last_block(model):
    require(not model.training, "model must be in eval mode")
    require(not model.use_memory and model.no_positions, "requires position-free context-only model")
    require(not model.append_routes_to_readout and model.regression_pool == "last",
            "requires original last-row context-only regressor")
    require(len(model.blocks) == 2, "requires the two archived decoder blocks")
    for block in model.blocks:
        attention = block.context
        require(attention is not None and attention.relative_bias is None and attention.window is None,
                "requires original unbiased full causal mask")
        require(not attention.dropout.training and attention.dropout.p == 0 and not block.use_memory,
                "requires frozen attention with dropout and memory disabled")
        require(attention.num_heads == 4 and attention.head_dim == 16 and attention.d_model == 64,
                "unexpected archived head shape")
        require(getattr(attention.forward, "__func__", None) is type(attention).forward,
                "requires original eager attention method")
    layer = model.blocks[-1]
    score = layer.context.score
    require(score.score_type in ("rbf", "dot") and score.normalize_qk == (score.score_type == "rbf"),
            "unexpected score type or Q/K normalization")
    return layer


def _positions(tokens, positions):
    if positions is None:
        return torch.full((len(tokens),), tokens.shape[1] - 1, dtype=torch.long, device=tokens.device)
    require(isinstance(positions, Tensor) and positions.shape == (len(tokens),)
            and positions.dtype == torch.long and positions.device == tokens.device,
            "query_positions must be an on-device int64 vector with one entry per row")
    require(bool(((positions >= 0) & (positions < tokens.shape[1])).all()), "query position out of bounds")
    return positions.detach().clone()


def _read(model, tokens, positions, mixed):
    with torch.autocast(tokens.device.type, torch.bfloat16, enabled=mixed):
        hidden, _ = model.encode(tokens)
        row = hidden[torch.arange(len(tokens), device=tokens.device), positions]
        return model.readout(row), row


def _watch_residual(layer, residual):
    def observe(_module, args):
        require(not residual, "unexpected repeated final block residual")
        residual.append(args[0].detach().clone())
    return layer.ffn_norm.register_forward_pre_hook(observe)


def _capture(model, tokens, positions, mixed):
    layer = _last_block(model)
    attention = layer.context
    batch, length, _ = tokens.shape
    b = torch.arange(batch, device=tokens.device)
    seen = {}
    residual = []

    def put(name, value):
        require(name not in seen, "unexpected repeated attention capture")
        seen[name] = value.detach().clone()

    def watch_qkv(_module, _args, output):
        projected = output.view(batch, length, 3, attention.num_heads, attention.head_dim)
        put("values", projected[:, :, 2, 0])

    def watch_score(module, args, output):
        query, keys = module._prepare(*args)
        if module.score_type == "rbf":
            # Both forward and expanded_radial_scores apply normalization.
            query, keys = module._prepare(query, keys)
            put("metric", module.metric()[0])
            put("bandwidth", module.bandwidth()[0])
        put("prepared_queries", query[b, 0, positions])
        put("prepared_keys", keys[:, 0])
        put("scores", output[b, 0, positions])

    def watch_probabilities(_module, _args, output):
        put("probabilities", output[b, 0, positions])

    def watch_context(_module, args):
        put("context", args[0])

    tracer = _TraceValueRead(positions, length, attention.num_heads, attention.head_dim, len(model.blocks))
    with ExitStack() as handles:
        handles.callback(attention.qkv.register_forward_hook(watch_qkv).remove)
        handles.callback(attention.score.register_forward_hook(watch_score).remove)
        handles.callback(attention.dropout.register_forward_hook(watch_probabilities).remove)
        handles.callback(attention.output.register_forward_pre_hook(watch_context).remove)
        handles.callback(_watch_residual(layer, residual).remove)
        with tracer if mixed else nullcontext():
            result = _read(model, tokens, positions, mixed)

    if mixed:
        require(tracer.calls == len(model.blocks) and tracer.operands is not None,
                "could not bind the BF16 probability and value operands")
        contracted_p, contracted_v = tracer.operands
        require(contracted_p.dtype == contracted_v.dtype == torch.bfloat16,
                "the observed autocast contraction did not consume BF16 operands")
        require(same_bits(tracer.write, seen["context"][b, positions, :attention.head_dim]),
                "traced BF16 contraction output does not match the original head slice")
    else:
        require(all(seen[k].dtype == torch.float32 for k in ("probabilities", "values", "context")),
                "FP32 mode did not expose FP32 operands and head")
        contracted_p, contracted_v = seen["probabilities"], seen["values"]
    require(same_bits(seen["probabilities"].to(contracted_p.dtype), contracted_p)
            and same_bits(seen["values"].to(contracted_v.dtype), contracted_v),
            "consumed weights or values differ from the native cast")
    allowed = attention._allowed_mask(length, tokens.device).index_select(0, positions)
    require(bool((contracted_p.masked_select(~allowed) == 0).all())
            and bool((seen["probabilities"].masked_select(~allowed) == 0).all()), "masked weight leaked")
    require(bool((contracted_p >= 0).all()), "consumed probability has negative entries")
    return result, seen, residual[0], allowed, contracted_p, contracted_v


def _continue(model, tokens, positions, mixed, stock_context, stock_residual, delta, dtype):
    layer = _last_block(model)
    attention = layer.context
    residual = []
    writes = []
    b = torch.arange(len(tokens), device=tokens.device)

    def replace(_module, args):
        require(not writes and len(args) == 1, "unexpected repeated output projection")
        original = args[0]
        require(same_bits(original, stock_context), "native pre-output context changed before issuing the edit")
        host = original[b, positions, :attention.head_dim]
        sum_wide = host.to(torch.float64) + delta
        issued = torch.where(delta != 0, sum_wide.to(dtype), host)
        require(bool(torch.isfinite(issued).all()), "rounded head edit overflowed")
        edited = original.clone()
        edited[b, positions, :attention.head_dim] = issued
        checked_outside = edited.clone()
        checked_outside[b, positions, :attention.head_dim] = host
        require(same_bits(checked_outside, original), "pre-output edit changed off-band coordinates")
        writes.append((edited.detach().clone(), issued.detach().clone(), host.detach().clone()))
        return (edited,)

    with ExitStack() as handles:
        handles.callback(attention.output.register_forward_pre_hook(replace).remove)
        handles.callback(_watch_residual(layer, residual).remove)
        logits, readout = _read(model, tokens, positions, mixed)
    require(len(residual) == len(writes) == 1, "expected one final read and write")
    edited, issued, host = writes[0]
    comparison = residual[0].clone()
    comparison[b, positions] = stock_residual[b, positions]
    require(same_bits(comparison, stock_residual), "last-block residual changed on an unedited query row")
    return logits, readout, edited, issued, issued.to(torch.float64) - host.to(torch.float64), residual[0]


@torch.inference_mode()
def capture(model, tokens: Tensor, query_positions: Tensor | None = None, *,
            autocast_bf16: bool = False) -> HeadCapture:
    """Freeze an exact eager reference with one guarded query position per row."""
    layer = _last_block(model)
    require(isinstance(tokens, Tensor) and tokens.ndim == 3 and tokens.is_contiguous()
            and tokens.dtype == torch.float32 and tokens.device.type in ("cpu", "cuda")
            and len(tokens) > 0 and tokens.shape[1] > 0,
            "requires a nonempty contiguous FP32 CPU/CUDA batch")
    require(type(autocast_bf16) is bool and bool(torch.isfinite(tokens).all()),
            "nonfinite carriers or invalid precision setting")
    if tokens.device.type == "cuda":
        require(torch.get_float32_matmul_precision() == "highest"
                and not torch.backends.cuda.matmul.allow_tf32,
                "turn off TF32 for the frozen eager comparison")
    positions = _positions(tokens, query_positions)
    frozen = tokens.detach().clone()
    stock, ref_readout = _read(model, frozen, positions, autocast_bf16)
    (logits, readout), seen, residual, allowed, p_eff, v_eff = _capture(
        model, frozen, positions, autocast_bf16)
    require(same_bits(stock, logits) and same_bits(readout, ref_readout),
            "instrumented logits or readout differ from the no-hook forward")
    base = seen["context"]
    require(base.dtype == (torch.bfloat16 if autocast_bf16 else torch.float32),
            "unexpected native pre-projection head dtype")
    delta = torch.zeros((len(tokens), layer.context.head_dim), device=tokens.device, dtype=torch.float64)
    clone_logits, clone_readout, clone_context, head, realized, clone_residual = _continue(
        model, frozen, positions, autocast_bf16, base, residual, delta, base.dtype)
    require(same_bits(clone_logits, stock) and same_bits(clone_context, base)
            and same_bits(clone_readout, ref_readout) and same_bits(clone_residual, residual)
            and bool((realized == 0).all()), "clone-no-op is not byte-identical to stock")
    pristine, pristine_readout = _read(model, frozen, positions, autocast_bf16)
    require(same_bits(pristine, stock) and same_bits(pristine_readout, ref_readout),
            "post-removal stock replay is not byte-identical")
    for item in (*seen.values(), stock, ref_readout, residual, p_eff, v_eff):
        require(bool(torch.isfinite(item).all()), "nonfinite attention capture")
    geometry = "radial" if layer.context.score.score_type == "rbf" else "dot"
    return HeadCapture(
        stock_logits=stock, query_positions=positions, allowed=allowed,
        prepared_queries=seen["prepared_queries"], prepared_keys=seen["prepared_keys"],
        scores=seen["scores"], probabilities=seen["probabilities"], contracted_probabilities=p_eff,
        values=seen["values"], contracted_values=v_eff, head_write=head, pre_output_context=base,
        post_attention_residual=residual, readout_input=ref_readout, metric=seen.get("metric"),
        bandwidth=seen.get("bandwidth"), geometry=geometry, autocast_bf16=autocast_bf16,
        contraction_traced=autocast_bf16, native_contraction_output_exact=True if autocast_bf16 else None,
        stock_capture_exact=True, clone_noop_exact=True,
        pristine_removal_exact=True, _model=model, _tokens=frozen,
    )


@torch.inference_mode()
def continue_head(reference: HeadCapture, delta: Tensor, *,
                  round_dtype: torch.dtype | None = None) -> HeadContinuation:
    """Issue per-request head deltas with one cast to the original pre-output dtype."""
    dtype = reference.head_write.dtype if round_dtype is None else round_dtype
    require(dtype == reference.head_write.dtype, "requested dtype is not the original head dtype")
    require(isinstance(delta, Tensor) and delta.shape == reference.head_write.shape
            and delta.device == reference.head_write.device and delta.dtype in (
                torch.bfloat16, torch.float32, torch.float64)
            and bool(torch.isfinite(delta).all()), "delta must be a finite on-device [batch, head_width] float tensor")
    specified = delta.detach().to(torch.float64).clone()
    logits, readout, context, issued, actual, residual = _continue(
        reference._model, reference._tokens, reference.query_positions,
        reference.autocast_bf16, reference.pre_output_context, reference.post_attention_residual,
        specified, dtype,
    )
    unchanged = (specified == 0).all(dim=-1)
    require(same_bits(logits[unchanged], reference.stock_logits[unchanged])
            and same_bits(readout[unchanged], reference.readout_input[unchanged]),
            "zero-edit request changed readout")
    require(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(readout).all())
            and bool(torch.isfinite(residual).all()), "nonfinite continuation")
    return HeadContinuation(logits, specified, issued, actual, context, residual, readout,
                            True, True, True, dtype)


@torch.inference_mode()
def audit_lifted_scores(reference: HeadCapture) -> LiftedScoreAudit:
    """Compare lifted score equations against actual selected-row scores."""
    query = reference.prepared_queries.to(torch.float64).unsqueeze(1)
    keys = reference.prepared_keys.to(torch.float64)
    if reference.geometry == "radial":
        metric = reference.metric.to(torch.float64)
        scale = reference.bandwidth.to(torch.float64).square()
        energy = -0.5 * (keys.square() * metric).sum(dim=-1) / scale
        logits = (query * keys * metric).sum(dim=-1) / scale + energy
    else:
        logits = (query * keys).sum(dim=-1) / (keys.shape[-1] ** 0.5)
        energy = torch.zeros_like(logits)
    actual = reference.scores.to(torch.float64)
    eligible = reference.allowed
    anchor = reference.query_positions[:, None]  # each query sees itself
    difference = actual - logits
    probs = logits.masked_fill(~eligible, -torch.inf).softmax(dim=-1)
    pdiff = (reference.probabilities.to(torch.float64) - probs).abs()
    effective = reference.contracted_probabilities.to(torch.float64)
    effective_diff = (effective - probs).abs()
    value_write = (effective[:, :, None] * reference.contracted_values.to(torch.float64)).sum(dim=1)
    write_error = (value_write - reference.head_write.to(torch.float64)).abs().amax(dim=-1)
    return LiftedScoreAudit(
        logits, energy, probs, difference.abs().masked_fill(~eligible, 0).amax(dim=-1),
        (difference - difference.gather(1, anchor)).abs().masked_fill(~eligible, 0).amax(dim=-1),
        pdiff.amax(dim=-1), 0.5 * pdiff.sum(dim=-1), 0.5 * effective_diff.sum(dim=-1), write_error,
    )
