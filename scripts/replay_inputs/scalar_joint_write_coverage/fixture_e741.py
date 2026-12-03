#!/usr/bin/env python3
"""Independent exact rational controls for scalar and joint fixed-key write coverage."""

from fractions import Fraction as F
from itertools import product
import json


def normalize(weights):
    total = sum(weights)
    assert total > 0
    return tuple(weight / total for weight in weights)


def scalar_3key_row(t, bases):
    return normalize((bases[0] / t, bases[1], bases[2] * t))


def antipodal_row(t, u):
    return normalize((t, 1 / t, u, 1 / u))


def scalar_write(row, values):
    return sum(weight * value for weight, value in zip(row, values))


def uniform_scores():
    return tuple(sorted({F(n, d) for n, d in product(range(1, 8), repeat=2)}))


def exposed_extreme_checks():
    """Test both reflected mass-floor bounds across varied bases and scalar payoffs."""
    unit = F(1)
    directions = uniform_scores()
    endpoints = (0, 2)
    payoffs = tuple(product((-2, 0, 3), repeat=3))
    all_bases = tuple(tuple(map(F, b)) for b in product((1, 2, 4), repeat=3))
    both = low_only = high_only = neither = 0
    gap_checks = 0
    for y in payoffs:
        maximum, minimum = max(y), min(y)
        covered_high = any(y[i] == maximum for i in endpoints)
        covered_low = any(y[i] == minimum for i in endpoints)
        both += covered_high and covered_low
        low_only += covered_low and not covered_high
        high_only += covered_high and not covered_low
        neither += not covered_low and not covered_high
        for bases in all_bases:
            total = sum(bases)
            floor_low = min((y[i] - minimum) * bases[i] / total for i in endpoints)
            floor_high = min((maximum - y[i]) * bases[i] / total for i in endpoints)
            assert (floor_low == 0) == covered_low
            assert (floor_high == 0) == covered_high
            for t in directions:
                row = scalar_3key_row(t, bases)
                witness = 0 if t <= unit else 2
                assert row[witness] >= bases[witness] / total
                observed = scalar_write(row, y)
                assert minimum + floor_low <= observed <= maximum - floor_high
                gap_checks += 1
    assert both and low_only and high_only
    # A single omitted group cannot uniquely carry two distinct extremes.
    assert not neither
    return {
        "bases": len(all_bases),
        "finite_queries_per_case": len(directions),
        "payoff_vectors": len(payoffs),
        "payoffs_with_both_extremes_covered": both,
        "payoffs_with_only_lower_extreme_covered": low_only,
        "payoffs_with_only_upper_extreme_covered": high_only,
        "two_sided_mass_floor_checks": gap_checks,
    }


def scalar_attainment_controls():
    """Give exact finite interior targets for one covered scalar interval."""
    bases = (F(1), F(2), F(1))
    values = (-1, 0, 1)
    interior = tuple(F(i, 96) for i in range(-95, 96))
    for target in interior:
        t = (1 + target) / (1 - target)
        assert scalar_write(scalar_3key_row(t, bases), values) == target
    ray_max_error = {}
    unit_bases = (F(1), F(1), F(1))
    for power in (1, 2, 4, 8, 16, 32):
        ratio = F(2**power)
        lower = scalar_write(scalar_3key_row(1 / ratio, bases), values)
        upper = scalar_write(scalar_3key_row(ratio, bases), values)
        assert lower == -upper and -1 < lower < upper < 1
        assert 1 - upper == F(2) / (ratio + 1)
        ray_max_error[str(power)] = str(1 - upper)
        # The center is non-exposed. A payoff maximum confined there is unattainable.
        center_payoff = scalar_write(scalar_3key_row(ratio, unit_bases), (0, 1, 0))
        assert center_payoff == 1 / (ratio + 1 + 1 / ratio) <= F(1, 3)
        assert ratio + 1 / ratio - 2 == (ratio - 1) ** 2 / ratio
    assert scalar_write(scalar_3key_row(F(1), unit_bases), (0, 1, 0)) == F(1, 3)
    assert scalar_write((F(1, 4), F(1, 2), F(1, 4)), (0, 1, 0)) == F(1, 2)
    return {
        "all_rational_targets_in_open_interval_have_positive_ratio_formula": True,
        "exact_interior_targets_checked": len(interior),
        "endpoint_ray_errors_by_power_of_two": ray_max_error,
        "non_exposed_middle_exact_maximum": "1/3",
        "non_exposed_middle_unrestricted_write": "1/2",
    }


def max_distance(left, right):
    return max(abs(x - y) for x, y in zip(left, right))


def two_value_write(row):
    p0, p1, p2, p3 = row
    return p0 + p1, p2 - p3


def check_two_value_exclusion(row):
    """E700's linear observable has a sharp L1 hole at the vertical-vertex midpoint."""
    s, b = two_value_write(row)
    assert 2 * s - 1 + b * b == (row[0] - row[1]) ** 2
    assert 0 <= abs(b) <= 1 and b * b <= abs(b)
    assert s + abs(b) >= F(1, 2)


def check_joint_exclusion(row, target, lower):
    """The product identity forbids crossing the midpoint of the target's two levels."""
    assert target[0] == target[1] and target[2] == target[3]
    assert target[0] - lower == target[2] + lower
    assert row[0] * row[1] == row[2] * row[3]
    assert max_distance(row, target) >= lower


def joint_attainment_controls():
    """Every payload vertex is exposed while the joint closure has holes."""
    unit = F(1)
    ray_power = (1, 2, 4, 8, 16, 32)
    max_vertex_error = F(0)
    for power in ray_power:
        ratio = F(2**power)
        rays = ((ratio, unit), (1 / ratio, unit), (unit, ratio), (unit, 1 / ratio))
        for i, (t, u) in enumerate(rays):
            row = antipodal_row(t, u)
            largest = max(row)
            assert row[i] == largest and tuple(row).count(largest) == 1
            target = tuple(F(int(i == j)) for j in range(4))
            off_target = 1 - row[i]
            assert max_distance(row, target) == off_target
            assert off_target <= 3 / ratio
            # For an arbitrary scalar payoff y, |E_p y − y_i| is at most
            # (max(y) − min(y)) times this off-target mass.
            if power == ray_power[-1]:
                max_vertex_error = max(max_vertex_error, off_target)
    absent_convex_pair = (F(1, 2), F(1, 2), F(0), F(0))
    left = antipodal_row(F(4), unit)
    right = antipodal_row(F(1, 4), unit)
    assert left == tuple(F(i, 25) for i in (16, 1, 4, 4))
    assert right == tuple(F(i, 25) for i in (1, 16, 4, 4))
    midpoint = tuple((x + y) / 2 for x, y in zip(left, right))
    assert midpoint[0] * midpoint[1] - midpoint[2] * midpoint[3] == F(9, 100)
    assert absent_convex_pair[0] * absent_convex_pair[1] == F(1, 4)
    controls = ((absent_convex_pair, F(1, 4)), (midpoint, F(9, 100)))
    exact_samples = 0
    for t, u in product(uniform_scores(), repeat=2):
        row = antipodal_row(t, u)
        for target, lower in controls:
            check_joint_exclusion(row, target, lower)
        check_two_value_exclusion(row)
        exact_samples += 1
    uniform = antipodal_row(unit, unit)
    assert two_value_write(uniform) == (F(1, 2), F(0))
    triangle_vertices = tuple(
        two_value_write(tuple(F(int(i == j)) for j in range(4))) for i in range(4)
    )
    assert triangle_vertices == ((1, 0), (1, 0), (0, 1), (0, -1))
    assert tuple((a + b) / 2 for a, b in zip(*triangle_vertices[2:])) == (0, 0)
    for target, lower in controls:
        assert max_distance(uniform, target) == lower
    return {
        "exposed_value_vertices": 4,
        "finite_query_rows_checked": exact_samples,
        "final_ray_max_vertex_error": str(max_vertex_error),
        "ray_checks": 4 * len(ray_power),
        "vertex_midpoint_target": list(map(str, absent_convex_pair)),
        "vertex_midpoint_exact_linf_distance": "1/4",
        "finite_route_left": list(map(str, left)),
        "finite_route_right": list(map(str, right)),
        "finite_route_midpoint": list(map(str, midpoint)),
        "finite_route_midpoint_exact_linf_distance": "9/100",
        "two_value_projection": {
            "vertex_midpoint_target": ["0", "0"],
            "finite_query_rows_checked": exact_samples,
            "sharp_l1_distance": "1/2",
            "sharpness_write": ["1/2", "0"],
        },
    }


def main():
    receipt = {
        "study": "kam-e741-scalar-joint-write-coverage-lean-v1",
        "method": "generated-exact-rational-exponential-coordinates",
        "scalar_mass_floor": exposed_extreme_checks(),
        "scalar_attainment": scalar_attainment_controls(),
        "joint_attainment": joint_attainment_controls(),
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
