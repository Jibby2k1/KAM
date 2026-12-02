"""Independent exact rational tests. Uses only generated fixed-score fixtures."""
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
from math import nextafter
from random import Random


def canonical_choices(d0, d1, scalar):
    displayed_0 = 0 if d0 - scalar >= 0 else 1
    displayed_1 = 0 if d1 - scalar >= 0 else 1
    pooled = 0 if (d0 - d1) / 2 >= 0 else 1
    return displayed_0, 1 - displayed_1, pooled


def direct_coverage(panel, value):
    return sum(left < value <= right for left, right in panel)


def exhaustive_real_subdivision(panel):
    endpoints = sorted({x for pair in panel for x in pair})
    if not endpoints:
        return 0
    snap = [endpoints[0] - 1, endpoints[-1] + 1, *endpoints]
    snap.extend((lo + hi) / 2 for lo, hi in zip(endpoints, endpoints[1:]))
    return max(direct_coverage(panel, t) for t in snap)


def sweep_coverage(panel):
    starts = Counter(left for left, right in panel if left < right)
    ends = Counter(right for left, right in panel if left < right)
    points = sorted(starts.keys() | ends.keys())
    count = best = events = 0
    for ep in points:
        # The compiled theorem models this pre-update count.
        assert count == direct_coverage(panel, ep)
        best = max(best, count)
        count += starts[ep] - ends[ep]
        assert count >= 0
        events += 1
    assert count == 0
    return best, events


def main():
    grid = tuple(Fraction(i, 4) for i in range(-8, 9))
    decision_checks = gold_checks = midpoint_checks = 0
    for d0, d1 in product(grid, repeat=2):
        lo, hi = sorted((d0, d1))
        c = (d0 + d1) / 2
        for label in (0, 1):
            n, m, pool = canonical_choices(d0, d1, c)
            assert (n == label and m == label) == (pool == label and d0 != d1)
            midpoint_checks += 1
        for b in grid:
            n, m, pool = canonical_choices(d0, d1, b)
            assert (n == pool and m == pool) == (lo < b <= hi)
            strict = n == pool and m == pool and d0 != b and d1 != b
            assert strict == (lo < b < hi)
            decision_checks += 1
            for label in (0, 1):
                assert (n == label and m == label) == (pool == label and lo < b <= hi)
                gold_checks += 1

    rng = Random(352346)
    tiny = list(combinations_with_replacement((Fraction(-1), Fraction(0), Fraction(1), Fraction(2)), 2))
    panels = [panel for size in range(4) for panel in combinations_with_replacement(tiny, size)]
    panels.extend(tuple((rng.choice(grid), rng.choice(grid)) for _ in range(rng.randrange(0, 24)))
                  for _ in range(512))
    events = 0
    for panel in panels:
        sweep, checked = sweep_coverage(panel)
        assert sweep == exhaustive_real_subdivision(panel)
        if panel:
            assert sweep == max(direct_coverage(panel, hi) for _, hi in panel)
            assert (sweep == len(panel)) == (max(lo for lo, _ in panel) < min(hi for _, hi in panel))
        events += checked
    split = ((Fraction(0), Fraction(1)), (Fraction(1), Fraction(2)))
    collision = ((Fraction(0), Fraction(3)), (Fraction(1), Fraction(3)), (Fraction(3), Fraction(4)))
    assert sweep_coverage(split)[0] == 1
    assert sweep_coverage(collision)[0] == 2

    robust_checks = 0
    for lo, hi, center, radius in product(grid, grid, grid, (Fraction(0), Fraction(1,4), Fraction(1,2), Fraction(1))):
        guard = all(lo < center + shift <= hi for shift in (-radius, -radius/2, 0, radius/2, radius))
        assert guard == (lo + radius < center <= hi - radius)
        robust_checks += 1

    a = Fraction.from_float(nextafter(1.0, 0.0))
    b = Fraction.from_float(1.0)
    edge_floats = (Fraction.from_float(-0.0), Fraction.from_float(0.0),
                   Fraction.from_float(nextafter(0.0, 1.0)), a, b, (a + b) / 2)
    near_tie_checks = 0
    for d0, d1, t in product(edge_floats, repeat=3):
        n, m, pool = canonical_choices(d0, d1, t)
        assert (n == pool and m == pool) == (min(d0, d1) < t <= max(d0, d1))
        near_tie_checks += 1
    print(json.dumps({
        "canonical_and_strict_dyadic_checks": decision_checks, "canonical_gold_checks": gold_checks,
        "midpoint_gold_checks": midpoint_checks, "binary64_boundary_checks": near_tie_checks,
        "radius_erosion_checks": robust_checks, "finite_interval_panels": len(panels),
        "endpoint_event_counts_checked": events,
        "touching_intervals_individual_and_global": [2, 1],
        "simultaneous_end_begin_maximum": 2, "native_rows_used": 0,
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
