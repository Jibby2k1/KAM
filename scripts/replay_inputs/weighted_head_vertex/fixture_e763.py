"""Exact vertex enumeration and checks for fixed-weight write geometry."""

from fractions import Fraction as F
from itertools import product
import json


def evaluate(weights: tuple[F, ...], values: tuple[F, ...]) -> tuple[F, F]:
    coordinate = sum(w * v for w, v in zip(weights, values, strict=True))
    cost = sum(w * (1 - v * v) / 2 for w, v in zip(weights, values, strict=True))
    return coordinate, cost


def vertex_minimum(weights: tuple[F, ...], b: F) -> F:
    best = None
    for i, weight in enumerate(weights):
        for signs in product((-1, 1), repeat=len(weights) - 1):
            rest = sum(w * sign for w, sign in zip(weights[:i] + weights[i + 1 :], signs, strict=True))
            t = (b - rest) / weight
            if abs(t) > 1:
                continue
            candidate = weight * (1 - t * t) / 2
            assert evaluate(weights, signs[:i] + (t,) + signs[i:]) == (b, candidate)
            best = candidate if best is None else min(best, candidate)
    assert best is not None
    return best


def main() -> None:
    counts = {}
    weights_by_name = {
        "equal_two": (F(1, 2), F(1, 2)),
        "skew_three": (F(1, 6), F(1, 3), F(1, 2)),
        "binary_four": tuple(F(2**i, 15) for i in range(4)),
    }
    grid = tuple(F(j, 3) for j in range(-3, 4))
    for label, weights in weights_by_name.items():
        candidate_by_b = {}
        for z in product(grid, repeat=len(weights)):
            b, v = evaluate(weights, z)
            if b not in candidate_by_b:
                candidate_by_b[b] = vertex_minimum(weights, b)
            assert candidate_by_b[b] <= v
        counts[label] = {"sampled_points": len(grid) ** len(weights),
                         "distinct_signed_means": len(candidate_by_b)}

    targets = tuple(F(j, 20) for j in range(-20, 21))
    for n in range(1, 6):
        weights = (F(1, n),) * n
        for b in targets:
            t = n * (1 + b) / 2
            remainder = t - t.numerator // t.denominator
            assert vertex_minimum(weights, b) == 2 * remainder * (1 - remainder) / n
    print(json.dumps({"sampled_by_weight": counts, "equal_weight_closed_form_checks": 5 * len(targets)},
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
