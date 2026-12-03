#!/usr/bin/env python3
"""Exact finite fixtures using enumeration and independent rational writes."""

import itertools
import json
import random
from fractions import Fraction as F


def selected_by_sort(scores, ordinals, count):
    return set(sorted(range(len(scores)), key=lambda item: (-scores[item], ordinals[item]))[:count])


def pair_cutoffs(scores, pairs):
    return all(scores[i] > scores[j] for i, j in pairs), all(scores[i] >= scores[j] for i, j in pairs)


def enumerate_boxes():
    grid = tuple(map(F, (-1, 0, 1)))
    intervals = tuple((lower, upper) for lower in grid for upper in grid if lower <= upper)
    box_count = selection_count = stable_checks = vertex_selection_count = 0
    strict_pass = weak_pass = stable_pass = 0
    for box in itertools.product(intervals, repeat=3):
        box_count += 1
        lower, upper = zip(*box, strict=True)
        vertices = tuple(itertools.product(*(tuple(sorted(set(interval))) for interval in box)))
        priorities = tuple(itertools.permutations(range(len(box))))
        for bits in itertools.product((False, True), repeat=len(box)):
            selection_count += 1
            chosen = {i for i, member in enumerate(bits) if member}
            pairs = tuple((i, j) for i in chosen for j in range(len(box)) if j not in chosen)
            endpoint = tuple(lower[i] - upper[j] for i, j in pairs)
            expected = (all(gap > 0 for gap in endpoint), all(gap >= 0 for gap in endpoint))
            actual_rows = [pair_cutoffs(row, pairs) for row in vertices]
            vertex_selection_count += len(actual_rows)
            assert tuple(map(all, zip(*actual_rows, strict=True))) == expected
            strict_pass += expected[0]
            weak_pass += expected[1]
            adverse = tuple(lower[i] if bits[i] else upper[i] for i in range(len(box)))
            assert adverse in vertices
            assert all(
                adverse[i] - adverse[j] == endpoint[k]
                and min(row[i] - row[j] for row in vertices) == endpoint[k]
                for k, (i, j) in enumerate(pairs)
            )
            for priority in priorities:
                expected_stable = all(
                    gap > 0 or (gap == 0 and priority[i] < priority[j])
                    for gap, (i, j) in zip(endpoint, pairs, strict=True)
                )
                actual_stable = all(
                    selected_by_sort(row, priority, len(chosen)) == chosen for row in vertices
                )
                assert actual_stable == expected_stable
                stable_checks += 1
                stable_pass += expected_stable
    return {
        "boxes": box_count,
        "selection_checks": selection_count,
        "vertex_selection_checks": vertex_selection_count,
        "strict_box_selection_passes": strict_pass,
        "weak_box_selection_passes": weak_pass,
        "stable_ordinal_checks": stable_checks,
        "stable_ordinal_passes": stable_pass,
    }


def sharp_uniform_controls():
    before = (F(3), F(1))
    adverse = (1, 0)
    favorable = tuple(reversed(adverse))
    tied = (F(2), F(2))
    eps = F(1)
    assert all(abs(x - y) == eps for x, y in zip(before, tied, strict=True))
    assert selected_by_sort(before, adverse, 1) == {0}
    assert selected_by_sort(tied, adverse, 1) == {1}
    assert selected_by_sort(tied, favorable, 1) == {0}
    assert before[0] - before[1] == 2 * eps
    for offset in (F(-1), F(0), F(1)):
        # This correlated subset of the box preserves a gap even if the box criterion fails.
        both_shifted = (1 + offset, offset)
        assert both_shifted[0] - both_shifted[1] == 1
    assert 1 - 1 < 0 + 1
    return {
        "uniform_radius": str(eps),
        "boundary_gap": str(before[0] - before[1]),
        "adverse_tie_membership_changes": True,
        "favorable_tie_membership_preserved": True,
        "correlated_shift_preserves_gap_outside_box_criterion": True,
    }


def write(route, weights, values):
    mass = sum(weights[i] for i in route)
    return tuple(sum(weights[i] * values[i][axis] for i in route) / mass for axis in range(len(values[0])))


def vector_difference(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def random_weighted_routes():
    rng = random.Random(725_011)
    nonzero = 0
    for trial in range(256):
        common_size = trial % 7
        coin = F(rng.randint(1, 31), rng.randint(1, 12))
        weights = tuple(F(rng.randint(1, 31), rng.randint(1, 12)) for _ in range(common_size))
        common = tuple(range(common_size))
        slots = len(weights) + 2
        weights += (coin, coin)
        values = tuple(
            tuple(F(rng.randint(-16, 16), rng.randint(1, 13)) for _ in range(3)) for _ in range(slots)
        )
        if trial % 11 == 0:
            values = values[:-1] + (values[-2],)
        i, j = slots - 2, slots - 1
        left = write((*common, i), weights, values)
        right = write((*common, j), weights, values)
        alpha = coin / (sum(weights[:-2]) + coin)
        delta = vector_difference(values[i], values[j])
        observed = vector_difference(left, right)
        assert observed == tuple(alpha * x for x in delta)
        assert sum(x * x for x in observed) == alpha * alpha * sum(x * x for x in delta)
        assert any(observed) == any(delta)
        gate = F(trial % 7 - 3, 5)
        residual = (F(1, 2), F(-4, 7), F(12))
        left_gated = tuple(base + gate * x for base, x in zip(residual, left, strict=True))
        right_gated = tuple(base + gate * x for base, x in zip(residual, right, strict=True))
        assert vector_difference(left_gated, right_gated) == tuple(gate * alpha * x for x in delta)
        nonzero += bool(any(observed))
    return {"rational_swaps": 256, "nonzero_swaps": nonzero, "identical_payload_swaps": 256 - nonzero}


def tied_branch_control():
    weights = tuple(map(F, (2, 3, 4, 2, 2)))
    values = tuple((F(value),) for value in (-1, 2, 7, 11, -5))
    before, after = write((0, 1, 2, 4), weights, values)[0], write((0, 1, 2, 3), weights, values)[0]
    assert (before, after) == (F(22, 11), F(54, 11))
    # Positive masses induce the same ordering as scores by monotonicity of exp.
    # Give one tied item a sequence of positive weights on either side of 2.
    count = 12
    for level in range(1, count + 1):
        delta = F(1, 2**level)
        for step, approaching in ((-delta, before), (delta, after)):
            moved = weights[:3] + (weights[3] + step, weights[4])
            route = selected_by_sort(moved, tuple(range(len(moved))), 4)
            observed = write(tuple(sorted(route)), moved, values)[0]
            assert observed == (before if step < 0 else (54 + 11 * step) / (11 + step))
            assert abs(observed - approaching) <= delta
    assert after - before == F(2, 11) * (11 - (-5))
    return {
        "common_mass": str(sum(weights[:3])),
        "tied_mass": str(weights[3]),
        "normalized_tied_mass": str(F(2, 11)),
        "left_limit": str(before),
        "right_limit": str(after),
        "signed_jump": str(after - before),
        "rational_samples_per_branch": count,
    }


def main():
    print(json.dumps({
        "study": "kam-e725-hard-route-jump-formal-v1",
        "method": "exact-rational-generated",
        "closed_box": enumerate_boxes(),
        "uniform_controls": sharp_uniform_controls(),
        "tied_write": random_weighted_routes(),
        "limit_control": tied_branch_control(),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
