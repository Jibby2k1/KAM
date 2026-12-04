"""Observe authentic FP32 decoder merges with a fixed stock terminal covector."""

from contextlib import ExitStack
from dataclasses import dataclass
import math

import torch

import final_rms_bend as rms
from frozen_suffix import edit_rows, same_words
import secant_path as secant


LAYERS = tuple(range(17, 33))
GROUPS = ("17–20", "21–24", "25–28", "29–32")
TERMS = ("attention", "mlp", "attention_add_rounding", "mlp_add_rounding")
MERGES = ("input", "attention_write", "after_attention", "mlp_write", "output")
require = secant.require


def tensor_words(value):
    return type(value) is torch.Tensor and value.dtype == torch.float32 and value.ndim == 3 and value.shape[0] == 1


def take_rows(value, boundary):
    require(tensor_words(value) and value.shape == boundary.stock.shape, "native residual merge has changed full-layout geometry")
    return value[0, boundary.target_start:].detach().clone()


class MergeObserver:
    def __init__(self, boundary, decoder_layers):
        self.boundary = boundary
        self.layers = decoder_layers
        self.captures = [dict() for _ in decoder_layers]

    def add(self, index, name, value):
        trace = self.captures[index]
        require(len(trace) < len(MERGES) and name == MERGES[len(trace)]
                and (index == 0 or tuple(self.captures[index-1]) == MERGES),
                "decoder merges were not executed once, consecutively and in order")
        trace[name] = take_rows(value, self.boundary)

    def pre_hook(self, index, name):
        def observe(_layer, args):
            require(len(args) == 1, "Llama decoder residual must use a single positional hidden-state tensor")
            self.add(index, name, args[0])

        return observe

    def post_hook(self, index, name, *, attention=False):
        def observe(_layer, _args, result):
            if attention:
                require(type(result) is tuple and len(result) >= 1, "registered Llama attention return tuple changed")
                result = result[0]
            self.add(index, name, result)

        return observe

    def install(self, cleanup):
        require(isinstance(cleanup, ExitStack) and len(self.layers) > 0, "nonempty decoder suffix required")
        for index, layer in enumerate(self.layers):
            modules = (layer, layer.self_attn, layer.post_attention_layernorm, layer.mlp)
            require(all(not item._forward_hooks and not item._forward_pre_hooks for item in modules),
                    "unexpected competing residual observer or modification")
            for hook in (
                layer.register_forward_pre_hook(self.pre_hook(index, "input")),
                layer.self_attn.register_forward_hook(self.post_hook(index, "attention_write", attention=True)),
                layer.post_attention_layernorm.register_forward_pre_hook(self.pre_hook(index, "after_attention")),
                layer.mlp.register_forward_hook(self.post_hook(index, "mlp_write")),
                layer.register_forward_hook(self.post_hook(index, "output")),
            ):
                cleanup.callback(hook.remove)

    def finish(self, lifted):
        require(all(tuple(block) == MERGES for block in self.captures), "some expected decoder merges were never observed")
        packed = torch.stack([torch.stack(tuple(block.values())) for block in self.captures])
        initial, attention, middle, mlp, terminal = packed.unbind(dim=1)
        require(bool(torch.isfinite(packed).all()) and same_words(initial[0], lifted[0, self.boundary.target_start:])
                and same_words(initial[1:], terminal[:-1]), "the observed residual chain is incomplete")
        require(same_words(initial+attention, middle) and same_words(middle+mlp, terminal),
                "the actual residual merges no longer equal their registered FP32 additions")
        return packed.cpu()


class ResidualShadow(rms.RMSShadow):
    def score(self, boundary, lifted):
        capture = getattr(self, "_terminal_capture", None)
        if capture is None:
            return super().score(boundary, lifted)

        def observe(_norm, args):
            require(not capture and len(args) == 1, "the final normalization had an unexpected invocation")
            capture.append(take_rows(args[0], boundary))

        # The inherited score observer checks that the norm has no competing hooks
        # before it calls this method. Install only while executing that same score.
        hook = self.norm.register_forward_pre_hook(observe)
        try:
            return super().score(boundary, lifted)
        finally:
            hook.remove()

    def tracer(self, boundary, lifted, *, stock_anchor=False):
        require(getattr(self, "_terminal_capture", None) is None, "overlapping terminal readout observation")
        observer = MergeObserver(boundary, self.layers)
        terminal_input = []
        self._terminal_capture = terminal_input
        try:
            with ExitStack() as cleanup:
                observer.install(cleanup)
                terminal_readout = self.readout(boundary, lifted, stock_anchor=stock_anchor)
        finally:
            del self._terminal_capture
        observed = observer.finish(lifted)
        require(len(terminal_input) == 1 and same_words(observed[-1, -1], terminal_input[0].cpu()),
                "last decoder output differs from the actual terminal RMS input words")
        return terminal_readout, observed

    def gold_weight(self, boundary):
        selected = self.head.weight.detach().index_select(0, boundary.target).double()
        return (selected*self.norm.weight.detach().double()).cpu()


def projected_trace(observed, readout, weights, stock_scales):
    require(type(observed) is torch.Tensor and observed.device.type == "cpu" and observed.dtype == torch.float32
            and observed.ndim == 4 and observed.shape[1] == len(MERGES)
            and min(observed.shape[i] for i in (0, 2, 3)) > 0
            and weights.shape == observed.shape[2:] and weights.dtype == torch.float64
            and weights.device.type == "cpu" and stock_scales.shape == (observed.shape[2],)
            and stock_scales.dtype == torch.float64 and stock_scales.device.type == "cpu"
            and bool((stock_scales > 0.).all()), "fixed stock covector and captured residual coordinates do not match")
    start, attn, mid, mlp, end = observed.double().unbind(dim=1)
    projection = weights/stock_scales[:, None]
    round_attn, round_mlp = mid-(start+attn), end-(mid+mlp)
    parts = torch.stack(tuple((item*projection).sum(dim=-1) for item in (attn, mlp, round_attn, round_mlp)), dim=1)
    measured = ((end-start)*projection).sum(dim=-1)
    exact_norm_input_numerator = (end[-1]*weights).sum(dim=-1)
    require(torch.allclose(exact_norm_input_numerator, readout.numerator, rtol=2e-11, atol=2e-11),
            "last decoder output does not project to the authentic terminal RMS input numerator")
    require(torch.allclose(parts.sum(dim=1), measured, rtol=2e-11, atol=2e-11),
            "raw writes plus measured addition residual do not close per layer and target")
    require(torch.allclose(parts.sum(dim=(0, 1)), ((end[-1]-start[0])*projection).sum(dim=-1), rtol=2e-11, atol=2e-11),
            "subsequent block increments do not telescope to the terminal fixed readout")
    return parts


@dataclass(frozen=True, repr=False)
class Stock:
    readout: rms.RMSReadout
    trace_projected: torch.Tensor
    weights: torch.Tensor
    initial_words: torch.Tensor


def anchor_stock(shadow, boundary, commitment, digest, old_scores):
    readout, observed = shadow.tracer(boundary, boundary.stock.float(), stock_anchor=True)
    require(commitment(readout.exact_score.words) == digest, "archived stock likelihood words changed")
    rms.score_anchor(readout, old_scores)
    weights = shadow.gold_weight(boundary)
    return Stock(readout, projected_trace(observed, readout, weights, readout.denominator),
                 weights, observed[0, 0].clone())


def summarize_change(observed, current, stock, old_rms):
    require(same_words(observed[0, 0], stock.initial_words),
            "edited source positions changed one of the answer rows directly at the intervention boundary")
    require(secant.exact(old_rms, rms.COMPONENTS), "the exact preceding RMS response is required")
    prior_replay = rms.response(stock.readout, current)
    require(all(secant.fp64_equal(prior_replay[name], old_rms[name]) for name in rms.COMPONENTS),
            "the measured terminal RMS decomposition did not exactly reproduce its prior response")
    fixed = prior_replay["fixed_stock_denominator"]
    projection = projected_trace(observed, current, stock.weights, stock.readout.denominator)
    paired = projection - stock.trace_projected
    require(paired.shape[0] == len(LAYERS) and paired.shape[0] % len(GROUPS) == 0,
            "the four preregistered equal decoder blocks have changed")
    packed = paired.reshape(len(GROUPS), len(LAYERS)//len(GROUPS), len(TERMS), paired.shape[-1]).sum(dim=1).mean(dim=-1)
    groups = {band: dict(zip(TERMS, map(float, row), strict=True)) for band, row in zip(GROUPS, packed, strict=True)}
    require(math.isclose(math.fsum(x for row in groups.values() for x in row.values()), fixed,
                         rel_tol=3e-11, abs_tol=3e-11), "the projected signal does not reconstruct the terminal residual change")
    return {"fixed_stock_denominator": fixed, "groups": groups}


def trace_tick(shadow, boundary, positions, path, stock, old_secant, old_rms):
    tick = old_secant["tick"]
    require(type(tick) is int and tick in rms.TICKS[1:] and old_rms["tick"] == tick
            and secant.exact(old_secant["endpoint_components"], ("stock", *secant.SIGNS))
            and secant.exact(old_rms["arms"], secant.SIGNS), "two exact predecessor signed doses required")
    require(type(positions) is tuple and bool(positions) and tuple(sorted(set(positions))) == positions
            and all(type(i) is int for i in positions) and 0 <= positions[0] <= positions[-1] < boundary.target_start,
            "source edits must remain strictly before the supplied-token readout rows")
    index = torch.tensor(positions, dtype=torch.int64, device=boundary.stock.device)
    require(same_words(boundary.stock.index_select(1, index).squeeze(0).cpu(), path.stock),
            "source bank did not replay archived stock words")
    rms.score_anchor(stock.readout, old_secant["endpoint_components"]["stock"])
    result = {}
    for sign, replacement in zip(secant.SIGNS, path.banks(tick), strict=True):
        merged = secant.splice_fp32(boundary.stock.float(), index, replacement)
        if tick == 256:
            exact = edit_rows(boundary.stock, positions, getattr(path, sign)).float()
            require(same_words(merged, exact), "unit-dose native words changed")
        reading, observed = shadow.tracer(boundary, merged)
        rms.score_anchor(reading, old_secant["endpoint_components"][sign])
        result[sign] = summarize_change(observed, reading, stock, old_rms["arms"][sign])
    return {"tick": tick, "arms": result}
