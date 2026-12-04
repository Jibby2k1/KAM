"""Observe the exact shadow pass and split gold response at the terminal RMSNorm."""

from dataclasses import dataclass
import math

import torch
from torch import nn

import secant_path as secant
from frozen_suffix import edit_rows, full_precision, same_words


TICKS = (0, 1, 32, 128, 256)
COMPONENTS = ("gold_logit", "fixed_stock_denominator", "changing_denominator", "norm_rounding", "head_rounding")
require = secant.require


@dataclass(frozen=True, repr=False)
class RMSReadout:
    exact_score: secant.Components
    numerator: torch.Tensor
    denominator: torch.Tensor
    ideal_gold: torch.Tensor
    projected_rounded_norm: torch.Tensor
    actual_gold: torch.Tensor


def verify_rows(pre, post, weight, gain, target, logits, epsilon):
    require(type(epsilon) is float and math.isfinite(epsilon) and epsilon > 0., "invalid terminal RMS epsilon")
    require(pre.ndim == 2 and post.shape == pre.shape and weight.ndim == 2
            and pre.shape[1] == gain.numel() == weight.shape[1] and gain.shape == (pre.shape[1],)
            and logits.shape == (pre.shape[0], weight.shape[0]) and target.shape == (pre.shape[0],)
            and pre.shape[0] > 0 and pre.shape[1] > 0, "terminal RMS and vocabulary readout shape drift")
    require(all(value.dtype == torch.float32 and value.device == pre.device
                for value in (pre, post, weight, gain, logits)) and target.dtype == torch.int64
            and target.device == pre.device and bool(((0 <= target) & (target < weight.shape[0])).all()),
            "terminal RMS diagnostic requires the original unmodified FP32 shadow readout")
    require(all(bool(torch.isfinite(value).all()) for value in (pre, post, gain, logits)),
            "nonfinite terminal RMS state")


def projected_readout(pre, post, weight, gain, target, logits, epsilon, exact_score):
    verify_rows(pre, post, weight, gain, target, logits, epsilon)
    rows = weight.index_select(0, target).double()
    require(bool(torch.isfinite(rows).all()), "nonfinite target vocabulary row")
    source = pre.double()
    scale = (source.square().mean(dim=-1)+epsilon).sqrt()
    numerator = ((rows*gain.double())*source).sum(dim=-1)
    ideal = numerator/scale
    ideal_norm = (source/scale[:, None])*gain.double()
    norm_budget = 64.*torch.finfo(torch.float32).eps*(1.+ideal_norm.abs())
    require(bool(((post.double()-ideal_norm).abs() <= norm_budget).all()),
            "the observed terminal operator is inconsistent with the registered RMS formula")
    stage = (rows*post.double()).sum(dim=-1)
    observed = logits.double().gather(1, target[:, None]).flatten()
    require(bool((scale > 0.).all()) and all(bool(torch.isfinite(x).all()) for x in (numerator, ideal, stage, observed)),
            "nonfinite terminal denominator or gold projection")
    require(secant.fp64_equal(float(observed.mean()), exact_score.scores["gold_logit"]),
            "the projected diagnostic must slice the original exact gold-logit rows")
    return RMSReadout(exact_score, *(x.detach().cpu() for x in (numerator, scale, ideal, stage, observed)))


class RMSShadow(secant.ComponentShadow):
    def readout(self, boundary, lifted, *, stock_anchor=False):
        require(type(self.head) is nn.Linear and self.head.bias is None and hasattr(self.norm, "variance_epsilon")
                and hasattr(self.norm, "weight") and not self.norm._forward_hooks
                and not self.norm._forward_pre_hooks and not self.head._forward_hooks
                and not self.head._forward_pre_hooks, "unexpected terminal RMS implementation, head bias or preexisting hook")
        captured = {}

        def norm_observer(_module, source, result):
            require("norm" not in captured and len(source) == 1 and type(source[0]) is torch.Tensor
                    and type(result) is torch.Tensor and result.shape == source[0].shape == boundary.stock.shape,
                    "unexpected final normalization input/output")
            captured["norm"] = (source[0].detach(), result.detach())

        def head_observer(_module, source, result):
            require("head" not in captured and len(source) == 1 and type(source[0]) is torch.Tensor
                    and type(result) is torch.Tensor, "unexpected final vocabulary head input/output")
            captured["head"] = (source[0].detach(), result.detach())

        norm_hook = self.norm.register_forward_hook(norm_observer)
        head_hook = self.head.register_forward_hook(head_observer)
        try:
            with torch.no_grad(), full_precision(lifted.device):
                words = self.score(boundary, lifted)
                require(set(captured) == {"norm", "head"}, "final readout did not invoke both authentic operators")
                pre, post = (array[0, boundary.target_start:] for array in captured["norm"])
                used, logits = captured["head"]
                require(same_words(post, used), "actual vocabulary head did not consume the captured normalized rows")
                score = secant.score_components(logits, words, boundary.target, stock_anchor=stock_anchor)
                reading = projected_readout(pre, post, self.head.weight.detach(), self.norm.weight.detach(),
                                           boundary.target, logits, self.norm.variance_epsilon, score)
        finally:
            head_hook.remove()
            norm_hook.remove()
        self.verify_frozen()
        return reading


def score_anchor(new, old):
    require(secant.exact(old, secant.COMPONENTS)
            and all(secant.fp64_equal(new.exact_score.scores[name], old[name]) for name in secant.COMPONENTS),
            "original secant archived likelihood or component mean is not exact")


def stock_readout(shadow, boundary, digest, commitment, archived):
    require(boundary.stock.dtype == torch.bfloat16, "expected the registered represented stock state")
    reading = shadow.readout(boundary, boundary.stock.float(), stock_anchor=True)
    require(commitment(reading.exact_score.words) == digest, "stock likelihood words changed from the original geometry seal")
    score_anchor(reading, archived)
    return reading


def response(stock, current):
    require(stock.actual_gold.shape == current.actual_gold.shape, "gold token row changes crossed the frozen input")
    fixed = (current.numerator-stock.numerator)/stock.denominator
    scale = current.numerator*(current.denominator.reciprocal()-stock.denominator.reciprocal())
    rms_round = ((current.projected_rounded_norm-current.ideal_gold)
                 -(stock.projected_rounded_norm-stock.ideal_gold))
    head_round = ((current.actual_gold-current.projected_rounded_norm)
                  -(stock.actual_gold-stock.projected_rounded_norm))
    observed = current.actual_gold-stock.actual_gold
    discrepancy = (observed-(fixed+scale+rms_round+head_round)).abs()
    require(bool((discrepancy <= 2e-11*(1.+observed.abs()+fixed.abs()+scale.abs())).all()),
            "stock-anchored RMS response failed FP64 arithmetic closure")
    return {name: float(values.mean()) for name, values in zip(COMPONENTS, (observed, fixed, scale, rms_round, head_round),
                                                               strict=True)}


def trace_tick(shadow, boundary, positions, path, stock, archived):
    tick = archived["tick"]
    require(type(tick) is int and tick in TICKS[1:] and secant.exact(archived["endpoint_components"],
                                                                   ("stock", *secant.SIGNS)),
            "unnamed RMS dose or missing anchored original endpoints")
    require(type(positions) is tuple and bool(positions) and tuple(sorted(set(positions))) == positions
            and all(type(i) is int for i in positions) and 0 <= positions[0] <= positions[-1] < boundary.stock.size(1),
            "registered frozen bank positions changed")
    indices = torch.tensor(positions, dtype=torch.int64, device=boundary.stock.device)
    require(same_words(boundary.stock.index_select(1, indices).squeeze(0).cpu(), path.stock),
            "registered source bank is not exact stock")
    score_anchor(stock, archived["endpoint_components"]["stock"])
    source = boundary.stock.float()
    out = {"tick": tick, "arms": {}}
    for side, replacement in zip(secant.SIGNS, path.banks(tick), strict=True):
        merged = secant.splice_fp32(source, indices, replacement)
        if tick == 256:
            expected = edit_rows(boundary.stock, positions, getattr(path, side)).float()
            require(same_words(merged, expected), "terminal normalization assay changed the exact original unit endpoint")
        reading = shadow.readout(boundary, merged)
        score_anchor(reading, archived["endpoint_components"][side])
        out["arms"][side] = response(stock, reading)
    return out
