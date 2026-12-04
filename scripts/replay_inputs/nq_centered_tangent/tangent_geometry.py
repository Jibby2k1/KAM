"""Test the physical representation of signed centered NQ write edits without scores."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import math

import numpy as np
import torch

from up_exchange import represented_add, same_words


GAUSSIAN_DOMAIN = "kam-nq-tangent-sham-v1"
RESOLUTION = 1e-12
REFERENCE_FRACTION = .01
CONTRAST_CAP = .5
BISECTIONS = 40
NORM_TOLERANCE = .05
RADIAL_TOLERANCE = .10
DIRECTION_MINIMUM = .95
MIDPOINT_TOLERANCE = .10
CHECKS = ("norms", "radial", "direction", "midpoint", "distinct")


@dataclass(frozen=True)
class Trial:
    alpha: float
    outgoing: torch.Tensor
    delta: torch.Tensor
    length: float


def require(check, message):
    if not check:
        raise ValueError(message)


def length(vector):
    result = float(torch.linalg.vector_norm(vector))
    require(math.isfinite(result), "nonfinite native vector norm")
    return result


def article_gaussian(protocol_sha, identifier, hidden):
    payload = f"{GAUSSIAN_DOMAIN}:{protocol_sha}:{identifier}".encode("ascii")
    seed = int.from_bytes(sha256(payload).digest()[:16], "little")
    generator = np.random.Generator(np.random.PCG64(seed))
    return torch.from_numpy(generator.standard_normal(hidden, dtype=np.float64))


def orthogonalize(candidate, axes):
    residual = candidate
    for _ in range(2):
        for axis in axes:
            residual = residual - torch.dot(residual, axis) * axis
    return residual


def unit_tangents(outgoing, removed, sham, gaussian):
    base = outgoing.double()
    base_norm = length(base)
    if base_norm == 0.:
        return None, "zero_outgoing_reference"
    radial = base / base_norm
    raw = sham.double() - removed.double()
    raw_norm = length(raw)
    tangent = orthogonalize(raw, (radial,))
    tangent_norm = length(tangent)
    if tangent_norm <= RESOLUTION * raw_norm:
        return None, "unresolved_evidence_tangent"
    evidence = tangent / tangent_norm
    control = orthogonalize(gaussian, (radial, evidence))
    control_norm = length(control)
    if control_norm <= RESOLUTION * length(gaussian):
        return None, "unresolved_control_tangent"
    control = control / control_norm
    require(all(abs(float(torch.dot(a, b))) <= RESOLUTION for a, b in combinations((radial, evidence, control), 2)),
            "an FP64 tangent direction did not resolve as orthogonal")
    return (radial, evidence, control, CONTRAST_CAP * tangent_norm), None


def trial(incoming, stock_up, outgoing, direction, alpha):
    if alpha == 0.:
        issued = stock_up
    else:
        candidate = (stock_up.double() + alpha * direction).to(stock_up.dtype)
        issued = torch.where(direction != 0., candidate, stock_up)
    after = represented_add(incoming, issued)
    require(bool(torch.isfinite(issued).all() and torch.isfinite(after).all()), "nonfinite represented tangent addition")
    move = after.double() - outgoing.double()
    return Trial(alpha, after, move, length(move))


def match_amplitude(incoming, stock_up, outgoing, direction, target, cap):
    lower = trial(incoming, stock_up, outgoing, direction, 0.)
    upper = trial(incoming, stock_up, outgoing, direction, cap)
    require(same_words(lower.outgoing, outgoing), "the tangent zero dose changed native words")
    if upper.length < target:
        return upper, False
    for _ in range(BISECTIONS):
        alpha = .5 * (lower.alpha + upper.alpha)
        test = trial(incoming, stock_up, outgoing, direction, alpha)
        require(lower.length <= test.length <= upper.length, "BF16 dose lost monotonicity inside the frozen bracket")
        if test.length < target:
            lower = test
        else:
            upper = test
    return (lower if target - lower.length <= upper.length - target else upper), True


def audit_trials(outgoing, radial, directions, trials, target):
    lengths = [item.length for item in trials]
    ratio = [norm / target for norm in lengths]
    spread = (max(lengths) - min(lengths)) / target
    norms_pass = all(norm > 0. and 1. - NORM_TOLERANCE <= value <= 1. + NORM_TOLERANCE
                     for norm, value in zip(lengths, ratio, strict=True)) and spread <= NORM_TOLERANCE
    radial_values = [float(torch.dot(item.delta, radial)) / item.length for item in trials] if all(lengths) else []
    direction_cosines = [float(torch.dot(item.delta, vector)) / item.length
                         for item, vector in zip(trials, directions, strict=True)] if all(lengths) else []
    radial_abs = max(map(abs, radial_values)) if radial_values else None
    radial_spread = max(radial_values) - min(radial_values) if radial_values else None
    direction_min = min(direction_cosines) if direction_cosines else None
    midpoint_ratio = max(length((trials[i].delta + trials[i + 1].delta) / 2.) / target for i in (0, 2))
    checks = {"norms": norms_pass,
              "radial": radial_abs is not None and radial_abs <= RADIAL_TOLERANCE and radial_spread <= RADIAL_TOLERANCE,
              "direction": direction_min is not None and direction_min >= DIRECTION_MINIMUM,
              "midpoint": midpoint_ratio <= MIDPOINT_TOLERANCE,
              "distinct": all(not same_words(a, b) for a, b in combinations((outgoing, *(x.outgoing for x in trials)), 2))}
    return checks, {"min_dose_ratio": min(ratio), "max_dose_ratio": max(ratio), "dose_spread_ratio": spread,
                    "max_abs_radial_cosine": radial_abs, "radial_cosine_spread": radial_spread,
                    "min_signed_direction_cosine": direction_min, "max_midpoint_ratio": midpoint_ratio}


def measure_cell(stock, removed, sham, gaussian, target):
    incoming, up, outgoing = stock.incoming, stock.stock_up, stock.outgoing
    basis, failed = unit_tangents(outgoing, removed, sham, gaussian)
    if failed is not None:
        return {"reason": failed}
    radial, evidence, control, cap = basis
    if target > cap:
        return {"reason": "insufficient_tangent_cap"}
    directions = (evidence, -evidence, control, -control)
    trials, reached = zip(*(match_amplitude(incoming, up, outgoing, direction, target, cap)
                            for direction in directions), strict=True)
    checks, metrics = audit_trials(outgoing, radial, directions, trials, target)
    return {"reason": None, "checks": checks, "metrics": {**metrics, "tangent_cap_over_dose": cap / target},
            "all_brackets_reached": all(reached)}


def measure_article(cells, gaussian):
    require(len(cells) == 12, "article loses a frozen fit, arm or checkpoint state")
    max_write = max(length(stock.outgoing.double() - stock.incoming.double()) for stock, _, _ in cells)
    if max_write == 0.:
        return None, [{"reason": "zero_native_write"} for _ in cells]
    target = REFERENCE_FRACTION * max_write
    return target, [measure_cell(stock, removed, sham, gaussian, target) for stock, removed, sham in cells]
