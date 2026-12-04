"""Conservative directional upper bounds for arbitrary finite BF16 rows."""

from dataclasses import dataclass
import math

import numpy as np
import torch


DIRECTION_MINIMUM = .95
DOSE_MULTIPLIER = 1.05
EPSILON = np.finfo(np.float64).eps


@dataclass(frozen=True)
class Certificate:
    upper_signed_alignment: float
    upper_support_energy: float
    affordable_coordinates: int
    below_threshold: bool


def require(check, message):
    if not check:
        raise ValueError(message)


def up(value):
    return np.nextafter(value, np.inf)


def down(value):
    return np.maximum(0., np.nextafter(value, -np.inf))


def directed_sum(values, round_outward):
    """Nonnegative pairwise sum using outward rounding at every addition."""
    stack = np.asarray(values, dtype=np.float64)
    if not len(stack):
        return np.float64(0.)
    while len(stack) > 1:
        even = len(stack) // 2 * 2
        pairs = round_outward(stack[:even:2] + stack[1:even:2])
        stack = np.concatenate((pairs, stack[even:])) if even < len(stack) else pairs
    return stack[0]


def word_steps(row):
    """Exact signed adjacent spacing, with +inf marking no finite neighbor."""
    require(isinstance(row, torch.Tensor) and row.dtype == torch.bfloat16 and row.device.type == "cpu"
            and row.ndim == 1 and len(row) > 0 and bool(torch.isfinite(row).all()), "expected a finite BF16 CPU row")
    contiguous = row.contiguous()
    words = contiguous.view(torch.int16).numpy().view(np.uint16)
    negative = (words & 0x8000) != 0
    zero = (words & 0x7fff) == 0
    current = contiguous.double().numpy()
    distance = []
    for toward_positive in (True, False):
        ascending = negative != toward_positive
        candidate = np.where(ascending, words + np.uint16(1), words - np.uint16(1))
        zero_step = np.uint16(0x0001 if toward_positive else 0x8001)
        candidate = np.where(zero, zero_step, candidate)
        word_tensor = torch.from_numpy(candidate.view(np.int16)).view(torch.bfloat16)
        other = torch.nextafter(contiguous, torch.full_like(contiguous, math.inf if toward_positive else -math.inf))
        require(torch.equal(word_tensor.view(torch.int16), other.view(torch.int16)),
                "signed BF16 neighbor from encoded words disagrees with nextafter")
        adjacent = word_tensor.double().numpy()
        gap = adjacent - current if toward_positive else current - adjacent
        finite = np.isfinite(gap)
        require(bool((gap > 0.).all() and (np.frexp(gap[finite])[0] == .5).all()),
                "strict BF16 finite spacing did not give an exact power-of-two difference")
        distance.append(gap)
    return tuple(distance)


def support_upper(weights, costs, budget):
    """Upper bound a binary support problem using a fractional dual certificate.

    Weights are nonnegative upper bounds, costs are exact lower bounds, and
    budget is an upper bound. Any trial multiplier is safe regardless of the
    rounding used to guess the fractional break point.
    """
    weights = np.asarray(weights, dtype=np.float64)
    costs = np.asarray(costs, dtype=np.float64)
    require(weights.ndim == costs.ndim == 1 and weights.shape == costs.shape and bool(np.isfinite(weights).all())
            and bool((weights >= 0.).all() and (costs > 0.).all()) and math.isfinite(budget) and budget >= 0.,
            "invalid directional support weights, costs or norm budget")
    affordable = (costs <= budget) & (weights > 0.)
    weights, costs = weights[affordable], costs[affordable]
    if not len(weights):
        return 0., 0
    bound = directed_sum(weights, up)
    ratio = weights / costs
    require(bool(np.isfinite(ratio).all()), "nonfinite support density")
    order = np.argsort(-ratio, kind="stable")
    cumulative = np.cumsum(costs[order], dtype=np.float64)
    break_at = int(np.searchsorted(cumulative, budget, side="right"))
    for index in range(max(0, break_at - 1), min(len(weights), break_at + 2)):
        multiplier = ratio[order[index]]
        terms = up(np.maximum(0., up(weights - down(multiplier * costs))))
        value = up(up(multiplier * budget) + directed_sum(terms, up))
        bound = min(bound, value)
    require(math.isfinite(bound) and bound >= 0., "invalid support-energy upper bound")
    return float(bound), len(weights)


def certify(direction, spacing, target):
    """Bound literal cosine and the frozen FP64 nearly-unit signed readout.

    No interpolation is assumed: the outgoing words may be any finite BF16
    vector, subject only to the original upper-dose budget. A bound at or above
    the directional threshold is unresolved, never proof of an achievable edit.
    """
    direction = np.asarray(direction, dtype=np.float64)
    require(direction.ndim == 1 and len(direction) > 0 and bool(np.isfinite(direction).all())
            and type(target) in (float, int) and math.isfinite(target) and target > 0., "invalid signed direction or target")
    positive, negative = map(np.asarray, spacing)
    require(positive.shape == negative.shape == direction.shape, "BF16 spacings and direction have different widths")
    delta = np.where(direction > 0., positive, negative)
    raw_square = np.square(direction)
    energy_upper = up(raw_square)
    norm_squared_lower = directed_sum(down(raw_square), down)
    require(norm_squared_lower > 0. and math.isfinite(norm_squared_lower), "direction does not have a resolved finite norm")
    # Use a scale-conservative allowance in addition to outward operations to
    # cover the frozen FP64 norm/dot reduction and comparison on these rows.
    arithmetic_slack = (16 * len(direction) + 32) * EPSILON
    dose = up(up(DOSE_MULTIPLIER * target) * up(1. + arithmetic_slack))
    budget = up(dose * dose)
    active = direction != 0.
    signed_support, count = support_upper(energy_upper[active], np.square(delta[active]), budget)
    cosine = up(np.sqrt(up(signed_support / min(1., norm_squared_lower))))
    # The cap of 1 applies to the exact normalized cosine. Include the slightly
    # nonunit frozen FP64 directional score and outward tolerance separately.
    threshold_bound = up(min(cosine, max(1., up(np.sqrt(directed_sum(energy_upper, up))))) + arithmetic_slack)
    return Certificate(float(threshold_bound), signed_support, count, bool(threshold_bound < DIRECTION_MINIMUM))
