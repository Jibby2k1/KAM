"""Enumerate geometrically matched controls on one blinded top-four support."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
import math

import torch


MASS_CALIPER = .05
NORM_RATIO = (.8, 1.25)
COUNT_KEYS = (
    "candidate_groups", "overlaps_evidence", "exact_complement", "contains_other_author_support",
    "nonpositive_baseline", "nonpositive_target", "mass_caliper_miss", "norm_caliper_miss", "matched",
)


@dataclass(frozen=True)
class Candidate:
    token_positions: tuple[int, ...]
    baseline_mass: float
    mass_error: float
    read_delta: torch.Tensor
    read_norm: float
    norm_error: float
    norm_ratio: float


@dataclass(frozen=True)
class ControlCensus:
    status: str
    total_mass: float
    evidence_mass: float
    evidence_read_delta: torch.Tensor | None
    evidence_read_norm: float | None
    counts: dict[str, int]
    candidates: tuple[Candidate, ...]


def _masses(probabilities, group):
    return float(probabilities[group].sum()), float(probabilities[~group].sum())


def _delta(probabilities, values, group, inside, outside, signed_mass):
    mean_inside = (probabilities[group] / inside) @ values[group]
    mean_outside = (probabilities[~group] / outside) @ values[~group]
    movement = signed_mass * (mean_inside - mean_outside)
    return movement, float(torch.linalg.vector_norm(movement))


@torch.no_grad()
def enumerate_mass_controls(
    token_positions: Sequence[int],
    probabilities: torch.Tensor,
    values: torch.Tensor,
    evidence: torch.Tensor,
    other_author_support: torch.Tensor,
    delta: float,
) -> ControlCensus:
    """Return fixed-cardinality controls ordered by mass, norm and token index.

    Supply the four selected native positions and their aligned CPU tensors.
    Probabilities are FP64 and may retain the native rounding of total mass.
    Values are promoted to FP64. Delta is the signed change in evidence mass.
    All metrics here refer to the ideal read before native issuance. Each
    enumerated candidate contributes to its first exclusion stage or to matched.
    """
    positions = tuple(token_positions)
    if (len(positions) != 4 or any(type(i) is not int or i < 0 for i in positions)
            or len(set(positions)) != 4):
        raise ValueError("four distinct nonnegative native positions are required")
    if (probabilities.shape != (4,) or probabilities.dtype != torch.float64
            or values.ndim != 2 or values.size(0) != 4 or values.size(1) == 0
            or values.dtype not in (torch.bfloat16, torch.float32, torch.float64)
            or any(mask.shape != (4,) or mask.dtype != torch.bool for mask in (evidence, other_author_support))
            or any(tensor.device.type != "cpu" for tensor in (probabilities, values, evidence, other_author_support))
            or not torch.isfinite(probabilities).all() or (probabilities < 0.).any()
            or not torch.isfinite(values).all()):
        raise ValueError("invalid CPU probabilities, value words or support masks")
    delta = float(delta)
    total = float(probabilities.sum())
    if not (math.isfinite(delta) and math.isfinite(total) and total > 0.):
        raise ValueError("the signed mass and total probability must be finite with a positive total")

    values = values.double()
    counts = dict.fromkeys(COUNT_KEYS, 0)
    candidates = []
    evidence_mass, complement_mass = _masses(probabilities, evidence)
    reference, reference_norm = None, None

    def result(status):
        return ControlCensus(status, total, evidence_mass, reference, reference_norm, counts, tuple(candidates))

    size = int(evidence.sum())
    if size == 0:
        return result("evidence_absent")
    if size == 4:
        return result("complement_absent")
    if min(evidence_mass, complement_mass) <= 0.:
        return result("nonpositive_reference_baseline")
    if min(evidence_mass + delta, complement_mass - delta) <= 0.:
        return result("nonpositive_reference_target")
    reference, reference_norm = _delta(probabilities, values, evidence, evidence_mass, complement_mass, delta)
    if not math.isfinite(reference_norm):
        raise ValueError("nonfinite evidence read geometry")
    if delta == 0.:
        return result("zero_mass_delta")
    if reference_norm == 0.:
        return result("zero_reference_read")

    for subset in combinations(range(4), size):
        counts["candidate_groups"] += 1
        group = torch.zeros(4, dtype=torch.bool, device="cpu")
        group[list(subset)] = True
        if (group & evidence).any():
            counts["overlaps_evidence"] += 1
            continue
        if torch.equal(group, ~evidence):
            counts["exact_complement"] += 1
            continue
        if (group & other_author_support).any():
            counts["contains_other_author_support"] += 1
            continue
        mass, outside = _masses(probabilities, group)
        if min(mass, outside) <= 0.:
            counts["nonpositive_baseline"] += 1
            continue
        if min(mass + delta, outside - delta) <= 0.:
            counts["nonpositive_target"] += 1
            continue
        mass_error = abs(mass - evidence_mass)
        if mass_error > MASS_CALIPER * total:
            counts["mass_caliper_miss"] += 1
            continue
        movement, norm = _delta(probabilities, values, group, mass, outside, delta)
        ratio = norm / reference_norm
        if not NORM_RATIO[0] <= ratio <= NORM_RATIO[1]:
            counts["norm_caliper_miss"] += 1
            continue
        counts["matched"] += 1
        native_positions = tuple(sorted(positions[i] for i in subset))
        candidates.append(Candidate(native_positions, mass, mass_error, movement, norm,
                                    abs(norm - reference_norm), ratio))

    candidates.sort(key=lambda item: (item.mass_error, item.norm_error, item.token_positions))
    return result("matched" if candidates else "no_match")
