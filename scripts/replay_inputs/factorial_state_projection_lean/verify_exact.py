#!/usr/bin/env python3
"""Exact rational witness checks, evaluated separately from Lean."""
from fractions import Fraction
from itertools import product
import json

# Encode intercept, content, placement and interaction using the Walsh signs.
SIGNS = ((1, 1, 1, 1), (-1, -1, 1, 1), (-1, 1, -1, 1), (1, -1, -1, 1))
VALUES = tuple(map(Fraction, ("-3/2", "-1/3", "0", "1/4", "2")))
TARGETS = tuple(map(Fraction, ("-5/8", "0", "7/6")))


def coefficient(values, signs):
    return sum(value * sign for value, sign in zip(values, signs, strict=True)) / 4


def replace(values, target):
    difference = target - coefficient(values, SIGNS[3])
    return tuple(value + sign * difference for value, sign in zip(values, SIGNS[3], strict=True))


def distance(x, y):
    return sum((a - b) ** 2 for a, b in zip(x, y, strict=True))


def main():
    edits = nearest = rotations = quantization_checks = 0
    gallery = list(product(VALUES, repeat=4))
    for index, x in enumerate(gallery):
        delta = coefficient(x, SIGNS[3])
        effects = tuple(coefficient(x, signs) for signs in SIGNS[:3])
        for target in TARGETS:
            edited = replace(x, target)
            assert coefficient(edited, SIGNS[3]) == target
            assert tuple(coefficient(edited, signs) for signs in SIGNS[:3]) == effects
            assert distance(x, edited) == 4 * (delta - target) ** 2
            assert replace(edited, target) == edited
            edits += 1

            # The comparison moves each of the main-effect coefficients independently.
            for offsets in product(map(Fraction, (-1, 0, 1)), repeat=3):
                y = tuple(
                    value + sum(SIGNS[k][j] * offsets[k] for k in range(3))
                    for j, value in enumerate(edited)
                )
                assert coefficient(y, SIGNS[3]) == target
                assert distance(x, y) == distance(x, edited) + distance(edited, y)
                assert (distance(x, y) == distance(x, edited)) == (y == edited)
                nearest += 1

            # Simulate independently rounded coordinates on a rational grid.
            quantized = tuple(Fraction(round(value * 8), 8) for value in edited)
            bound = sum(abs(a - b) for a, b in zip(edited, quantized, strict=True)) / 4
            assert abs(coefficient(quantized, SIGNS[3]) - target) <= bound
            quantization_checks += 1

        single = x[:3] + (x[3] - 4 * delta,)
        assert coefficient(single, SIGNS[3]) == 0
        assert distance(x, single) == 4 * distance(x, replace(x, 0))

        y = gallery[(index * 129 + 17) % len(gallery)]
        other = coefficient(y, SIGNS[3])
        x_sham = replace(x, delta + other)
        y_sham = replace(y, other - delta)
        assert distance(x, x_sham) + distance(y, y_sham) == (
            distance(x, replace(x, 0)) + distance(y, replace(y, 0))
        )
        assert coefficient(x_sham, SIGNS[3]) * delta + coefficient(y_sham, SIGNS[3]) * other == (
            delta ** 2 + other ** 2
        )
        rotations += 1
    print(json.dumps({
        "factorial_quartets": len(gallery),
        "target_edits": edits,
        "closest_comparisons": nearest,
        "rational_rounding_bounds": quantization_checks,
        "rotated_shams": rotations,
        "actual_bf16_cast_checked": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
