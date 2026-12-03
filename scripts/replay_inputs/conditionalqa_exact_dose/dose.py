"""Exact dyadic dose intervals and strict endpoint sweep, independent of custody."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product


GRID = (Q(0), Q(1, 4), Q(1, 2), Q(1), Q(2), Q(4), Q(8))
METRICS = ("direction", "raw_strict")


def need(test, code):
    if not test:
        raise ValueError("e588-" + code)


@dataclass(frozen=True)
class Interval:
    lower: Q
    upper: Q | None
    zero_included: bool

    def contains(self, value):
        left = value > self.lower or value == 0 and self.zero_included
        return left and (self.upper is None or value < self.upper)


def strict_intersection(conditions):
    """Intersect γ≥0 with intercept+slope*γ>0 for every constraint."""
    lo, hi = Q(0), None
    zero_included = True
    for intercept, slope in conditions:
        if slope == 0:
            if intercept <= 0:
                return None
        else:
            crossing = Q(-intercept, slope)
            if slope > 0 and crossing >= lo:
                lo = crossing
                zero_included = False
            if slope < 0 and (hi is None or crossing < hi):
                hi = crossing
            if hi is not None and hi <= lo:
                return None
    return Interval(lo, hi, zero_included)


def dyadic_columns(rows):
    """Lift all score words to one common exact positive power-of-two denominator."""
    parts = [tuple(float(x).as_integer_ratio() for x in row) for row in rows]
    common = max(q.bit_length() for row in parts for _, q in row)
    return tuple(tuple(p << (common - q.bit_length()) for p, q in row) for row in parts)


def family_intervals(left_zero, right_zero, left_arm, right_arm, exclusive):
    """Store only directions supported by the two original exclusive sets."""
    a, b = tuple(map(sorted, exclusive))
    need(len(a) > 0 and len(b) > 0 and set(a).isdisjoint(b), "two-nonempty-exclusive-sets")
    support = a + b
    n = len(a)
    left0, right0, left1, right1 = dyadic_columns(
        tuple(tuple(row[i] for i in support) for row in (left_zero, right_zero, left_arm, right_arm))
    )

    def inequalities(metric):
        for i, j in product(range(n), range(n, len(support))):
            l0, r0 = left0[i] - left0[j], right0[j] - right0[i]
            l1, r1 = left1[i] - left1[j], right1[j] - right1[i]
            if metric == "direction":
                yield l0+r0, l1+r1-l0-r0
            else:
                yield l0, l1-l0
                yield r0, r1-r0

    return {key: strict_intersection(inequalities(key)) for key in METRICS}


def contains(item, value):
    return item is not None and item.contains(value)


def exact_mixed_predicates(left_zero, right_zero, left_arm, right_arm, exclusive, dose):
    """Independent direct rational mixing and min/max evaluation for the witness."""
    a, b = tuple(map(sorted, exclusive))
    joined = a + b
    def mix(origin, endpoint):
        output = {}
        for i in joined:
            x, y = Q(float(origin[i])), Q(float(endpoint[i]))
            output[i] = x + dose * (y - x)
        return output
    left, right = mix(left_zero, left_arm), mix(right_zero, right_arm)
    lmargin = min(left[i] for i in a) - max(left[j] for j in b)
    rmargin = min(right[j] for j in b) - max(right[i] for i in a)
    dmargin = min(left[i] - right[i] for i in a) - max(left[j] - right[j] for j in b)
    return {"direction": dmargin > 0, "raw_strict": lmargin > 0 and rmargin > 0,
            "direction_bottleneck_tie": dmargin == 0, "raw_bottleneck_tie": lmargin == 0 or rmargin == 0}


def sweep(items):
    """Return the exact optimum and an internal rational witness.

    All positive crossings exclude intervals starting or ending there. Only
    zero may have a closed endpoint. Adding the fixed split at one cannot
    change the maximum and makes the shrinkage/extrapolation counts exact.
    """
    actual = [i for i in items if i is not None]
    starts = Counter(i.lower for i in actual)
    stops = Counter(i.upper for i in actual if i.upper is not None)
    axis = sorted((set(starts) | set(stops) | {Q(1)}) - {Q(0)})
    # (dose representative, count). The representatives stay private.
    atoms = [(Q(0), sum(i.zero_included for i in actual))]
    previous = Q(0)
    active = starts[previous]
    for position in axis:
        need(position > previous > -1 and 0 <= active <= len(actual), "ordered-nonnegative-sweep")
        atoms.append(((previous + position) / 2, active))
        at_event = active - stops[position]
        need(0 <= at_event <= len(actual), "strict-crossing-count")
        atoms.append((position, at_event))
        active = at_event + starts[position]
        previous = position
    atoms.append((previous + 1, active))
    need(active == sum(i.upper is None for i in actual), "exact-unbounded-tail")
    witness, optimum = max(atoms, key=lambda row: row[1])
    need(sum(contains(i, witness) for i in items) == optimum, "independent-optimal-sweep-count")
    fixed = {str(g): sum(contains(i, g) for i in items) for g in GRID}
    need(atoms[0][1] == fixed["0"] and next(n for g, n in atoms if g == 1) == fixed["1"],
         "exact-frozen-grid-boundaries")
    return witness, {
        "maximum_over_nonnegative_doses": optimum,
        "maximum_on_zero_to_one": max(n for g, n in atoms if g <= 1),
        "maximum_at_one_or_above": max(n for g, n in atoms if g >= 1),
        "exact_fixed_dose_counts": fixed,
        "pairwise_nonempty_dose_intervals": len(actual),
        "unbounded_tail_count": active,
        "positive_crossing_groups_including_fixed_one": len(axis),
        "all_best_doses_require_above_one": all(g > 1 for g, n in atoms if n == optimum),
    }
