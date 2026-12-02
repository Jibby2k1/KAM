"""Independent exact rational checks for the two-slot displacement geometry."""

from fractions import Fraction as F
from itertools import product
import json


def plus(x, y):
    return tuple(a + b for a, b in zip(x, y))


def minus(x, y):
    return tuple(a - b for a, b in zip(x, y))


def average(x, y):
    return tuple((a + b) / F(2) for a, b in zip(x, y))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def squared(x):
    return dot(x, x)


def cmp_root_sum_to_root(a, b, threshold_sq):
    """Compare sqrt(a)+sqrt(b) to sqrt(threshold_sq) using rational operations."""
    assert min(a, b, threshold_sq) >= 0
    remainder = threshold_sq - a - b
    if remainder < 0:
        return 1
    return (4 * a * b > remainder**2) - (4 * a * b < remainder**2)


def budgets_sq_terms(q0, q1, d0, d1):
    dq2 = squared(minus(q0, q1))
    dd2 = squared(minus(d0, d1))
    return (
        (dq2 * squared(d0), squared(q1) * dd2),
        (dq2 * squared(d1), squared(q0) * dd2),
        (dq2 * squared(average(d0, d1)), squared(average(q0, q1)) * dd2),
    )


def verify():
    grid = tuple(product((-1, 0, 1), repeat=2))
    reversals = key_only = query_only = scales = 0
    for q0, q1, d0, d1 in product(grid, repeat=4):
        m0, m1 = dot(q0, d0), dot(q1, d1)
        dq, dd = minus(q0, q1), minus(d0, d1)
        query_term, key_term = dot(dq, average(d0, d1)), dot(average(q0, q1), dd)
        assert m0 - m1 == query_term + key_term
        assert query_term == F(dot(dq, d0) + dot(dq, d1), 2)
        assert key_term == F(dot(q0, dd) + dot(q1, dd), 2)
        for x, y in ((q0, q1), (d0, d1)):
            assert cmp_root_sum_to_root(squared(x), squared(y), 4 * squared(average(x, y))) >= 0
        if m0 <= 0 or m1 >= 0:
            continue
        reversals += 1
        raw = m0 - m1
        for left, right in budgets_sq_terms(q0, q1, d0, d1):
            assert cmp_root_sum_to_root(left, right, raw**2) >= 0
        for s0, s1 in ((F(1, 4), F(2, 3)), (F(7, 5), F(7, 5)), (F(3), F(1, 8))):
            lower0, lower1 = s0 * m0, -s1 * m1
            assert min(lower0, lower1) > 0 and lower0 / s0 + lower1 / s1 == raw
            if s0 == s1:
                assert lower0 + lower1 == s0 * raw
            scales += 1
        if q0 == q1:
            assert raw**2 <= squared(q0) * squared(dd)
            key_only += 1
        if d0 == d1:
            assert raw**2 <= squared(d0) * squared(dq)
            query_only += 1

    translations = 0
    for q, a, b in product(grid, repeat=3):
        for shift in ((25, -3), (-12, 31)):
            assert dot(q, minus(plus(a, shift), plus(b, shift))) == dot(q, minus(a, b))
            translations += 1
    q0, q1, d0, d1 = (1, 1), (-1, 1), (1, 1), (1, -1)
    assert dot(q0, d0) == 2 and dot(q1, d1) == -2
    first, second, centered = budgets_sq_terms(q0, q1, d0, d1)
    assert first == second == (8, 8) and centered == (4, 4)
    assert cmp_root_sum_to_root(*first, 16) > 0
    assert cmp_root_sum_to_root(*second, 16) > 0
    assert cmp_root_sum_to_root(*centered, 16) == 0
    assert dot(minus(q0, q1), average(d0, d1)) == dot(average(q0, q1), minus(d0, d1)) == 2
    for a, b, c, d in [((1,), (-2,), (1,), (1,)), ((1,), (1,), (1,), (-2,))]:
        assert dot(a, c) == 1 and dot(b, d) == -2
        assert all(cmp_root_sum_to_root(*parts, 9) == 0 for parts in budgets_sq_terms(a, b, c, d))

    return {"arithmetic": "exact rational plus squared comparison of nonnegative radicals",
            "grid_placements": len(grid)**4, "strict_two_view_reversals": reversals,
            "one_sided_query_reversals": query_only, "one_sided_key_reversals": key_only,
            "scaled_positive_margin_checks": scales, "shared_key_translation_checks": translations,
            "one_dimensional_equality_cases": 2,
            "sharp_plane_witness": {"signed_query_contribution": 2, "signed_key_contribution": 2,
                                    "midpoint_budget": 4, "both_endpoint_budgets_strictly_larger": True}}


if __name__ == "__main__":
    print(json.dumps(verify(), separators=(",", ":"), sort_keys=True))
