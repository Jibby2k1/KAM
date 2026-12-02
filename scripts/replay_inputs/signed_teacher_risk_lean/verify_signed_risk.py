"""Enumerate balanced and missing-cue risks with exact rational arithmetic."""

from fractions import Fraction
from itertools import product
import json


CUES = tuple(product((-1, 1), repeat=4))
GRID = (Fraction(-3, 2), Fraction(0), Fraction(2, 3))


def signal(first_product_weight, last_product_weight, signs):
    a, b, c, d = signs
    return first_product_weight * a * b + last_product_weight * c * d


def score(target, estimate):
    errors = [(truth - prediction) ** 2 for truth, prediction in zip(target, estimate)]
    return sum(errors) / len(errors)


def main():
    rows = {
        "all_sign_assignments": len(CUES),
        "affine": 0,
        "with_two_product_features": 0,
        "cue_free": 0,
        "one_hidden_cue": 0,
        "exact_two_product": 0,
        "fixed_cue_nonuniform_witness": 0,
    }
    affine_cases = list(product(GRID, repeat=5))
    for u, v in product(GRID, repeat=2):
        truths = [signal(u, v, signs) for signs in CUES]
        assert sum(truths) == 0
        for bias, *weights in affine_cases:
            affine = [bias + sum(w * s for w, s in zip(weights, signs)) for signs in CUES]
            affine_cost = bias ** 2 + sum(w ** 2 for w in weights)
            risk = score(truths, affine)
            assert risk == u ** 2 + v ** 2 + affine_cost
            assert (risk == u ** 2 + v ** 2) == all(w == 0 for w in (bias, *weights))
            rows["affine"] += 1
            for p, q in ((GRID[0], GRID[2]), (GRID[2], GRID[0]), (u, v)):
                mixed = [pred + signal(p, q, signs) for pred, signs in zip(affine, CUES)]
                assert score(truths, mixed) == (u - p) ** 2 + (v - q) ** 2 + affine_cost
                rows["with_two_product_features"] += 1
        assert score(truths, truths) == 0
        rows["exact_two_product"] += 1
        for constant in GRID:
            risk = score(truths, [constant] * len(CUES))
            assert risk == u ** 2 + v ** 2 + constant ** 2
            assert (risk == u ** 2 + v ** 2) == (constant == 0)
            rows["cue_free"] += 1
        for a, b, c in product((-1, 1), repeat=3):
            left = [signal(u, v, (a, b, c, d)) for d in (-1, 1)]
            right = [signal(u, v, (d, a, b, c)) for d in (-1, 1)]
            for constant in (*GRID, u * a * b, v * b * c):
                l_score, r_score = score(left, [constant] * 2), score(right, [constant] * 2)
                assert l_score == (u * a * b - constant) ** 2 + v ** 2
                assert r_score == (v * b * c - constant) ** 2 + u ** 2
                assert (l_score == v ** 2) == (constant == u * a * b)
                assert (r_score == u ** 2) == (constant == v * b * c)
                rows["one_hidden_cue"] += 2
        fixed = signal(u, v, (1, 1, 1, 1))
        assert fixed == u + v and score([fixed], [u + v]) == 0
        rows["fixed_cue_nonuniform_witness"] += 1
    print(json.dumps({"status": "verified_balanced_cue_fixture", **rows}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
