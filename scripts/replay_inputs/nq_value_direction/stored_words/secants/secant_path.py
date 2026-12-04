"""Trace the original FP32 shadow at fixed stock-to-BF16-endpoint secants."""

from dataclasses import dataclass
import math
import struct

import torch

from frozen_suffix import FrozenShadow, edit_rows, full_precision, same_words


ARMS = ("oracle_full", "oracle_span", "natural_x")
BANKS, HOSTS, SIGNS = ("W", "C"), ("removed", "sham"), ("plus", "minus")
DENOMINATOR, TICKS = 256, (0, 1, 2, 8, 32, 64, 128, 256)
PARTS = ("odd", "even")
COMPONENTS = ("log_likelihood", "gold_logit", "logsumexp")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(values, keys):
    return type(values) is dict and set(values) == set(keys)


def fp64_equal(a, b):
    return struct.pack("!d", a) == struct.pack("!d", b)


def inner(a, b):
    return float(torch.dot(a.reshape(-1), b.reshape(-1)))


def bank_matrix(tensor, shape, dtype):
    require(type(tensor) is torch.Tensor and tensor.device.type == "cpu" and tensor.dtype == dtype
            and tuple(tensor.shape) == shape and not tensor.requires_grad and bool(torch.isfinite(tensor).all()),
            "secant source bank violates exact frozen shape, dtype or finiteness")


@dataclass(frozen=True, repr=False)
class EndpointPath:
    stock: torch.Tensor
    plus: torch.Tensor
    minus: torch.Tensor
    gradient64: torch.Tensor

    def __post_init__(self):
        require(type(self.stock) is torch.Tensor and self.stock.ndim == 2 and min(self.stock.shape) > 0,
                "secant source bank has no physical rows")
        shape = tuple(self.stock.shape)
        for words in (self.stock, self.plus, self.minus):
            bank_matrix(words, shape, torch.bfloat16)
        bank_matrix(self.gradient64, shape, torch.float64)
        require(not any(same_words(x, y) for x, y in ((self.stock, self.plus), (self.stock, self.minus),
                                                      (self.plus, self.minus))),
                "qualified native endpoint words lost their distinctness")

    def banks(self, tick):
        require(type(tick) is int and tick in TICKS, "unexpected frozen secant tick")
        if tick == 0:
            stock32 = self.stock.float()
            return stock32, stock32
        if tick == DENOMINATOR:
            return self.plus.float(), self.minus.float()
        base = self.stock.double()
        fraction = tick / DENOMINATOR
        return tuple((base + fraction * (endpoint.double() - base)).float()
                     for endpoint in (self.plus, self.minus))

    def vjp(self, plus, minus):
        base = self.stock.double()
        d_plus, d_minus = plus.double()-base, minus.double()-base
        odd = (d_plus-d_minus)/2.
        even = (d_plus+d_minus)/2.
        return {"odd": inner(self.gradient64, odd), "even": inner(self.gradient64, even)}


def prepare_path(stock, endpoints, gradient):
    require(exact(endpoints, SIGNS), "planned signed endpoint pair changed")
    bank_matrix(gradient, tuple(stock.shape), torch.float32)
    return EndpointPath(stock, endpoints["plus"], endpoints["minus"], gradient.double())


def splice_fp32(stock32, indices, words):
    require(type(stock32) is torch.Tensor and stock32.ndim == 3 and stock32.shape[0] == 1
            and stock32.dtype == torch.float32 and indices.device == stock32.device
            and indices.ndim == 1 and indices.numel() > 0 and indices.dtype == torch.int64
            and tuple(words.shape) == (indices.numel(), stock32.shape[-1])
            and words.dtype == torch.float32 and words.device.type == "cpu", "bad FP32 stock splice geometry")
    replacement = words.to(device=stock32.device, non_blocking=False).unsqueeze(0)
    merged = stock32.index_copy(1, indices, replacement)
    require(same_words(merged.index_select(1, indices), replacement), "issued FP32 words changed on device")
    return merged


@dataclass(frozen=True, repr=False)
class Components:
    words: torch.Tensor
    scores: dict
    max_decomposition_error: float


def score_components(logits, words, target, *, stock_anchor=False):
    require(logits.dtype == torch.float32 and logits.ndim == 2 and words.dtype == torch.float64
            and target.dtype == torch.long and target.shape == words.shape == (logits.shape[0],)
            and words.device == logits.device == target.device and bool(torch.isfinite(logits).all())
            and bool(torch.isfinite(words).all()) and bool((words <= 0).all()),
            "captured head logits or original normalized likelihood words changed")
    exact_likelihood = torch.nn.functional.log_softmax(logits.double(), dim=-1).gather(1, target[:, None]).flatten()
    require(same_words(words, exact_likelihood), "components do not reproduce the original likelihood words")
    gold = logits.double().gather(1, target[:, None]).view(-1)
    partition = torch.logsumexp(logits.double(), dim=-1)
    error = float((words-(gold-partition)).abs().max())
    max_scale = max(1., float(gold.abs().max()), float(partition.abs().max()))
    require(error <= 2e-12*max_scale, "gold and partition arithmetic do not reconstruct the original likelihood")
    # The stored runner averaged stock on CPU and edited words on device.
    mean_score = float((words.cpu() if stock_anchor else words).mean())
    out = {"log_likelihood": mean_score, "gold_logit": float(gold.mean()), "logsumexp": float(partition.mean())}
    require(all(math.isfinite(value) for value in out.values()), "score component is nonfinite")
    return Components(words.detach().cpu(), out, error)


class ComponentShadow(FrozenShadow):
    """Read the unmodified parent score once and observe its exact LM-head output."""

    def components(self, boundary, lifted, *, stock_anchor=False):
        require(not self.head._forward_hooks and not self.head._forward_pre_hooks,
                "unexpected existing hooks at the frozen head")
        captured = []

        def observe(_module, _args, result):
            require(not captured and type(result) is torch.Tensor, "expected exactly one original LM-head result")
            captured.append(result.detach())

        hook = self.head.register_forward_hook(observe)
        try:
            with torch.no_grad(), full_precision(lifted.device):
                words = self.score(boundary, lifted)
                require(len(captured) == 1, "shadow score omitted the native logit source")
                result = score_components(captured[0], words, boundary.target, stock_anchor=stock_anchor)
        finally:
            hook.remove()
        self.verify_frozen()
        return result


def stock_component(shadow, boundary, wanted_digest, commitment):
    require(boundary.stock.dtype == torch.bfloat16, "old stock state is not represented BF16")
    out = shadow.components(boundary, boundary.stock.float(), stock_anchor=True)
    require(commitment(out.words) == wanted_digest, "exact original normalized stock likelihood words changed")
    return out


@dataclass(frozen=True, repr=False)
class Cell:
    stock: Components
    path: EndpointPath
    endpoint_components: dict
    indices: torch.Tensor


def endpoint_cell(shadow, boundary, loc, stock, path, original):
    require(type(loc) in (tuple, list) and bool(loc) and
            tuple(loc) == tuple(sorted(set(loc))) and all(type(i) is int for i in loc)
            and 0 <= loc[0] <= loc[-1] < boundary.stock.size(1)
            and len(loc) == path.stock.size(0)
            and exact(original["shadow"], ("stock", *SIGNS, *PARTS))
            and exact(original["predicted"], PARTS), "archived endpoint score or source position shape changed")
    indices = torch.tensor(loc, dtype=torch.long, device=boundary.stock.device)
    require(same_words(boundary.stock.index_select(1, indices).squeeze(0).cpu(), path.stock),
            "represented original source bank failed exact native stock parity")
    require(fp64_equal(stock.scores["log_likelihood"], original["shadow"]["stock"]),
            "archived FP32 stock mean changed")
    endpoint_components = {}
    stock32 = boundary.stock.float()
    for sign, bank in zip(SIGNS, (path.plus, path.minus), strict=True):
        patched = splice_fp32(stock32, indices, bank.float())
        exact_original = edit_rows(boundary.stock, loc, bank).float()
        require(same_words(patched, exact_original), "unit secant failed its exact lifted archived BF16 endpoint")
        observed = shadow.components(boundary, patched)
        require(fp64_equal(observed.scores["log_likelihood"], original["shadow"][sign]),
                "unit secant changed a sealed original endpoint likelihood mean")
        endpoint_components[sign] = observed
    predictions = path.vjp(path.plus, path.minus)
    require(all(math.isclose(predictions[part], original["predicted"][part], rel_tol=1e-11, abs_tol=2e-12)
                for part in PARTS), "sealed stock likelihood covector failed its original represented VJP")
    return Cell(stock, path, endpoint_components, indices)


def output_edges(stock, plus, minus):
    fields = {}
    for name in COMPONENTS:
        s, a, b = (obs.scores[name] for obs in (stock, plus, minus))
        fields[name] = {"odd": (a-b)/2., "even": (a-s)/2.+(b-s)/2.}
    return fields


def trace_cell(shadow, boundary, cell):
    output = []
    for tick in TICKS:
        plus, minus = cell.path.banks(tick)
        if tick == 0:
            require(same_words(plus, cell.path.stock.float()) and same_words(minus, plus),
                    "stock anchor changed exact represented words")
            plus_scores = minus_scores = cell.stock
        elif tick == DENOMINATOR:
            plus_scores, minus_scores = (cell.endpoint_components[sign] for sign in SIGNS)
        else:
            base = boundary.stock.float()
            plus_scores, minus_scores = (shadow.components(boundary, splice_fp32(base, cell.indices, words))
                                         for words in (plus, minus))
        physics = cell.path.vjp(plus, minus)
        edges = output_edges(cell.stock, plus_scores, minus_scores)
        point = {"tick": tick, "effects": edges, "represented_vjp": physics,
                 "endpoint_components": {"stock": cell.stock.scores, "plus": plus_scores.scores,
                                         "minus": minus_scores.scores},
                 "max_per_token_decomposition_error": max(cell.stock.max_decomposition_error,
                                                          plus_scores.max_decomposition_error,
                                                          minus_scores.max_decomposition_error)}
        output.append(point)
    return output
