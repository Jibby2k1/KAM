"""Detached two-block Gram policy and exact off-path counter geometry."""
from collections import Counter
from dataclasses import dataclass
from math import fsum, isfinite, sqrt

from source_e340 import need

ACTIVE = "active"
SMALL = "small_or_zero_norm"
CANCEL = "near_cancellation"
BOUND = "scale_outside_bounds"
NO_EDIT = "unengaged_symmetric_direction"
REASONS = (ACTIVE, SMALL, CANCEL, BOUND, NO_EDIT)
PATHOLOGY = (SMALL, CANCEL, BOUND)
ARMS = ("native_teacher", "balanced", "reversed")


@dataclass(frozen=True)
class Gram:
    aa: float
    ab: float
    bb: float
    reference_norm: float

    def validate(self):
        need(all(isfinite(v) for v in (self.aa, self.ab, self.bb, self.reference_norm))
             and min(self.aa, self.bb, self.reference_norm) >= 0, "invalid_gradient_gram")
        root = sqrt(self.aa) * sqrt(self.bb)
        need(abs(self.ab) <= root * (1 + 1e-12), "gradient_gram_not_positive_semidefinite")
        return self

    def norm(self, first, second):
        pieces = (first * first * self.aa, 2 * first * second * self.ab, second * second * self.bb)
        need(all(isfinite(v) for v in pieces), "nonfinite_gradient_combination")
        total = fsum(pieces)
        need(total >= -1e-12 * fsum(abs(v) for v in pieces), "invalid_negative_combination_energy")
        return sqrt(max(0.0, total))


def agree(got, want, spec):
    error = abs(got - want)
    return (isfinite(got) and isfinite(want) and error <=
            spec["norm_abs_tolerance"] + spec["norm_rtol"] * abs(want))


@dataclass(frozen=True)
class Decision:
    reason: str
    balanced: tuple
    reversed: tuple
    block_norms: tuple
    reference_norm: float
    cosine: object
    separation_relative: float

    def for_arm(self, arm):
        need(arm in ARMS, "invalid_E340_arm")
        if arm == "native_teacher" or self.reason != ACTIVE:
            return None
        return self.balanced if arm == "balanced" else self.reversed


def choose(gram, spec):
    gram.validate()
    norm0, norm1, reference = sqrt(gram.aa), sqrt(gram.bb), gram.reference_norm
    square_root_product = norm0 * norm1
    cosine = max(-1.0, min(1.0, gram.ab / square_root_product)) if square_root_product else None
    def native(reason, separation=0.0):
        return Decision(reason, (1.0, 1.0), (1.0, 1.0), (norm0, norm1), reference, cosine, separation)

    native_prediction = gram.norm(1, 1)
    need(agree(native_prediction, reference, spec), "native_aux_gradient_gram_mismatch")
    if min(norm0, norm1, reference) <= spec["min_norm"]:
        return native(SMALL)

    low, high = spec["min_relative_weight"], spec["max_relative_weight"]
    weight0 = min(high, max(low, sqrt(norm1 / norm0)))
    weight1 = min(high, max(low, sqrt(norm0 / norm1)))
    pairs = ((weight0, weight1), (weight1, weight0))
    norms = [gram.norm(*weights) for weights in pairs]
    if any(n <= spec["min_uncancelled_ratio"] * (w0 * norm0 + w1 * norm1)
           for n, (w0, w1) in zip(norms, pairs)):
        return native(CANCEL)
    scales = [reference / norm for norm in norms]
    if any(not spec["min_global_scale"] <= value <= spec["max_global_scale"] for value in scales):
        return native(BOUND)
    fixed = [tuple(scale * w for w in weights) for scale, weights in zip(scales, pairs)]
    separation = gram.norm(fixed[0][0] - fixed[1][0], fixed[0][1] - fixed[1][1]) / reference
    if separation < spec["min_edit_delta_relative"]:
        return native(NO_EDIT, separation)
    need(all(agree(gram.norm(*weights), reference, spec) for weights in fixed),
         "analytic_normalization_failed")
    return Decision(ACTIVE, *fixed, (norm0, norm1), reference, cosine, separation)


class CounterAudit:
    def __init__(self):
        self.steps = 0
        self.counts = Counter()
        self.actual = Counter()

    def add(self, decision, arm):
        need(decision.reason in REASONS and arm in ARMS, "invalid_telemetry_event")
        self.steps += 1
        self.counts[decision.reason] += 1
        weights = decision.for_arm(arm)
        self.actual["changed_aux_step" if weights is not None else "exact_native_aux_step"] += 1

    def report(self):
        need(self.steps > 0 and sum(self.counts.values()) == sum(self.actual.values()) == self.steps,
             "off_path_counter_denominator_changed")
        return {
            "eligible_audited_steps": self.steps,
            "decisions_at_each_live_state": {name: self.counts[name] for name in REASONS},
            "actual_update_uses": {name: self.actual[name] for name in
                                   ("exact_native_aux_step", "changed_aux_step")},
            "active_fraction": self.counts[ACTIVE] / self.steps,
            "pathology_fallback_fraction": sum(self.counts[name] for name in PATHOLOGY) / self.steps,
        }


def normalize_vjp(raw, cotangent, norm, epsilon, visible=True):
    """Exact-expression VJP in either strict norm branch. The boundary is unscoped."""
    need(len(raw) == len(cotangent) == 4 and epsilon > 0 and norm >= 0
         and norm != epsilon, "unsupported_normalizer_derivative_boundary")
    if not visible:
        return tuple(0 * item for item in cotangent)
    if norm < epsilon:
        return tuple(item / epsilon for item in cotangent)
    projection = sum(x * g for x, g in zip(raw, cotangent)) / (norm * norm)
    return tuple((g - projection * x) / norm for x, g in zip(raw, cotangent))
