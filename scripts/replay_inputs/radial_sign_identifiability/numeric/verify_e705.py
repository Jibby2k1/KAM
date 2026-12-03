#!/usr/bin/env python3
"""Independent interval-width check by direct grid partition recurrence."""

from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import sys


def adaptive_leaves(lo, hi, left):
    if left == 0:
        return [(lo, hi)]
    cut = (lo + hi)//2
    assert lo < cut < hi
    return adaptive_leaves(lo, cut, left-1) + adaptive_leaves(cut, hi, left-1)


def transferred_width(lo, hi, ratio):
    """Closed difference of the two fractional-linear endpoint images."""
    a, b = Q(lo, 64), Q(hi, 64)
    return ratio*(b-a) / ((1+(ratio-1)*a)*(1+(ratio-1)*b))


def check_interval_mixture(intervals, ratio):
    spans = [(right-left, transferred_width(left, right, ratio)) for left, right in intervals]
    assert sum(n for n, _ in spans) == 56
    return {"uniform_world_mean_width": str(sum(n*x for n, x in spans)/56),
            "maximum_world_width": str(max(x for _, x in spans)),
            "minimum_world_width": str(min(x for _, x in spans))}


def independent_check(receipt):
    assert 57 == receipt["gadgets"]
    assert 114 == receipt["strict_comparisons_per_world_policy"]
    assert 228 == receipt["physical_key_appearances_per_world_policy"]
    masses = {Q(3*cell+i, 192) for i in (1, 2) for cell in range(4,60)}
    assert len(masses) == 112 == receipt["worlds"]
    assert all(x*64 not in range(4, 61) for x in masses)
    assert receipt["crossed_gadgets_per_world"] == {"default": 0, "static": 4, "adaptive": 4}

    boundaries = [4] + [(20+56*j+2)//5 for j in range(1, 5)] + [60]
    assert boundaries == [4, 15, 26, 38, 49, 60]
    assert boundaries[1:-1] == receipt["static_grid_numerators"]
    banks = {
        "default": [(4, 60)],
        "static": list(zip(boundaries, boundaries[1:])),
        "adaptive": adaptive_leaves(4, 60, 4),
    }
    ratios = (Q(1, 4), Q(1, 2), Q(1), Q(2), Q(4))
    for group, cuts in banks.items():
        assert receipt["version_cells_by_number_of_original_grid_cells"][group] == dict(
            Counter(str(b-a) for a, b in cuts))
        for rho in ratios:
            assert receipt["readout_widths"][group][str(rho)] == check_interval_mixture(cuts, rho)
        assert receipt["fixed_high_gap_probe"]["widths"][group] == check_interval_mixture(cuts, Q(1,32))
    assert receipt["fixed_high_gap_probe"]["ordered_keys"] == ["Y", "X"]
    assert Q(60, 4) / 32 < 1
    assert Q(4, 60) / 32 == Q(1, 480)
    assert Q(1, 481) == Q(4, 60) / (32+Q(4, 60))
    assert Q(15, 47) == Q(60, 4) / (32+Q(60, 4))
    for n in range(4, 61):
        # Exact sign constraints for every default comparison on all possible worlds.
        assert Q(n, 64-n)/(32**2) < Q(4,60)
        assert Q(n, 64-n)*(32**2) > Q(60,4)

    strict_improvements = 0
    for j in range(4, 60):
        static = next(pair for pair in banks["static"] if pair[0] <= j < pair[1])
        adaptive = next(pair for pair in banks["adaptive"] if pair[0] <= j < pair[1])
        for ratio in ratios:
            strict_improvements += transferred_width(*adaptive, ratio) < transferred_width(*static, ratio)
    assert strict_improvements == 56*5
    return {
        "status": "independent-grid-check-passed",
        "exact_mean_minimum_and_maximum_widths_compared": len(banks)*(len(ratios)+1)*3,
        "independent_neutral_leaves": {policy: len(cuts) for policy, cuts in banks.items()},
        "adaptive_strictly_narrows_each_cell_ratio_against_static": strict_improvements,
        "prior_high_gap_order_constant": True,
        "default_label_invariance_checked_continuously": True,
    }


if __name__ == "__main__":
    received = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(independent_check(received), sort_keys=True, separators=(",", ":")))
