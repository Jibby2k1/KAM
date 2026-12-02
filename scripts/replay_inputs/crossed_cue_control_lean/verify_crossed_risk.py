"""Enumerate the balance and conditional risk of the crossed cue products."""

from fractions import Fraction
from itertools import product
import json


SIGNS = (-1, 1)
GRID = (Fraction(-2), Fraction(0), Fraction(1, 3), Fraction(5, 4))


def main():
    buckets = {}
    mapped = set()
    for a, b, c, d in product(SIGNS, repeat=4):
        first, second = a * b, c * d
        crossed_left, crossed_right = a * c, b * d
        assert first * second == crossed_left * crossed_right
        record = (a, first, crossed_left, crossed_right)
        assert record not in mapped
        mapped.add(record)
        buckets.setdefault((a, crossed_left, crossed_right), []).append((first, second))
    assert len(buckets) == 8 and len(mapped) == 16
    conditional_checks = 0
    for (_, left, right), values in buckets.items():
        assert len(values) == 2
        assert sorted(v[0] for v in values) == sorted(v[1] for v in values) == [-1, 1]
        for u, v, guess in product(GRID, repeat=3):
            targets = [u * a + v * b for a, b in values]
            assert sum(targets) == 0
            mean_error = sum((y - guess) ** 2 for y in targets) / 2
            assert mean_error == (u + v * left * right) ** 2 + guess ** 2
            conditional_checks += 1
    print(json.dumps({
        "status": "verified_exact_crossed_products",
        "sign_worlds": len(mapped),
        "conditional_fibers": len(buckets),
        "conditional_mean_squared_risk_checks": conditional_checks,
        "different_conditional_variance_witness": [4, 0],
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
