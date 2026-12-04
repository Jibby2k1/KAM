"""Bound an ideal uniform group-score shift under one strict native support."""

from dataclasses import dataclass
import math

import torch


GUARD_ULPS = 8


@dataclass(frozen=True)
class StableGroupShift:
    status: str
    stock_fraction: float | None
    target_fraction: float
    required_shift: float | None
    lower: float
    upper: float
    near_bounds: tuple[str, ...] = ()
    log_odds_residual: float | None = None


def _log_exp_components(scores):
    pivot = int(scores.argmax())
    peak = float(scores[pivot])
    remainder = math.fsum(math.exp(float(score) - peak) for i, score in enumerate(scores) if i != pivot)
    return peak, math.log1p(remainder)


def _sigmoid(log_odds):
    if log_odds < 0.:
        term = math.exp(log_odds)
        return term / (1. + term)
    return 1. / (1. + math.exp(-log_odds))


def _near(shift, bound, numerical_terms):
    if not math.isfinite(bound):
        return False
    unit = max(math.ulp(term) for term in (shift, bound, *numerical_terms))
    return abs(shift - bound) <= GUARD_ULPS * unit


def stable_group_shift(scores, support, group, target_fraction, *, top_k=4) -> StableGroupShift:
    """Analyze a single CPU FP32 score row containing only legal keys.

    The score offset applies to every annotated key, including omitted keys.
    The open interval (lower, upper) is the ideal strict-route guard. Absent
    pairs produce infinite bounds. Near a finite boundary, use at least eight
    binary64 ULPs at the largest resolution of the shift, bound and evaluated
    log terms and report uncertainty on either side. This is a numerical
    caution rather than an outward-rounded certificate. An equal reported
    binary64 stock fraction needs no edit. A feasible ideal shift can still
    round away or change the route when applied to native FP32 scores.
    """
    if (scores.ndim != 1 or not scores.numel() or scores.dtype != torch.float32
            or scores.device.type != "cpu" or not torch.isfinite(scores).all()
            or any(mask.shape != scores.shape or mask.dtype != torch.bool or mask.device != scores.device
                   for mask in (support, group))
            or type(top_k) is not int or top_k < 1 or int(support.sum()) != min(top_k, scores.numel())):
        raise ValueError("expected finite CPU FP32 legal scores and exact-size Boolean support and group masks")
    target = float(target_fraction)
    if not 0. < target < 1.:
        raise ValueError("the target evidence fraction must lie strictly between zero and one")

    promoted = scores.double()
    selected_group = promoted[support & group]
    selected_other = promoted[support & ~group]
    omitted_group = promoted[~support & group]
    omitted_other = promoted[~support & ~group]
    lower = (float(omitted_other.max()) - float(selected_group.min())
             if omitted_other.numel() and selected_group.numel() else -math.inf)
    upper = (float(selected_other.min()) - float(omitted_group.max())
             if omitted_group.numel() and selected_other.numel() else math.inf)

    if (~support).any():
        selected_min, omitted_max = float(promoted[support].min()), float(promoted[~support].max())
        if selected_min <= omitted_max:
            status = "stock_tied" if selected_min == omitted_max else "stock_not_top_k"
            return StableGroupShift(status, None, target, None, lower, upper)
    if not selected_group.numel() or not selected_other.numel():
        fraction = float(bool(selected_group.numel()))
        return StableGroupShift("pure_support", fraction, target, None, lower, upper)

    group_peak, group_relative_log = _log_exp_components(selected_group)
    other_peak, other_relative_log = _log_exp_components(selected_other)
    score_terms = (group_peak, -other_peak, group_relative_log, -other_relative_log)
    old_fraction = _sigmoid(math.fsum(score_terms))
    target_logs = (math.log(target), -math.log1p(-target))
    if target == old_fraction:
        residual = math.fsum((*score_terms, *(-term for term in target_logs)))
        return StableGroupShift("already_same", old_fraction, target, 0., lower, upper, log_odds_residual=residual)
    shift = math.fsum((*target_logs, *(-term for term in score_terms)))
    residual = math.fsum((*score_terms, shift, *(-term for term in target_logs)))
    resolution_terms = (*target_logs, group_relative_log, other_relative_log)
    near = tuple(name for name, bound in (("lower", lower), ("upper", upper)) if _near(shift, bound, resolution_terms))

    if near:
        status = "boundary_uncertified"
    elif shift < lower:
        status = "outside_lower"
    elif shift > upper:
        status = "outside_upper"
    elif shift == 0. or abs(residual) > GUARD_ULPS * max(map(math.ulp, resolution_terms)):
        status = "offset_uncertified"
    else:
        status = "ideal_strict_feasible"
    return StableGroupShift(status, old_fraction, target, shift, lower, upper, near, residual)
