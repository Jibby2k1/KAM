"""Exact rational examples for the fixed-bank, shared-value mixture theorem."""

from fractions import Fraction as F
from itertools import product
import json


def write(exp_x: F, exp_y: F) -> tuple[F, F]:
    inverse_y = 1 / exp_y
    horizontal = exp_x + 1 / exp_x
    normalizer = horizontal + exp_y + inverse_y
    return horizontal / normalizer, (exp_y - inverse_y) / normalizer


def mix(weights: tuple[F, ...], writes: tuple[tuple[F, F], ...]) -> tuple[F, F]:
    return tuple(sum(w * x for w, x in zip(weights, coordinate, strict=True))
                 for coordinate in zip(*writes, strict=True))


def corners(weights: tuple[F, ...]) -> set[F]:
    return {sum(w * sign for w, sign in zip(weights, signs, strict=True))
            for signs in product((-1, 1), repeat=len(weights))}


def distance_to_corners(b: F, values: set[F]) -> F:
    return min(abs(b - value) for value in values)


def main() -> None:
    exp_scores = tuple(F(2) ** j for j in range(-3, 4))
    rows = tuple(write(r, t) for r, t in product(exp_scores, repeat=2))
    for s, b in rows:
        assert abs(b) <= 1 - s and 1 - b * b <= 2 * s
        assert 1 - abs(b) <= 2 * s

    same = (F(1, 2), F(1, 2))
    skew = (F(1, 3), F(2, 3))
    counts = {}
    for label, weights in (("equal_two", same), ("unequal_two", skew)):
        boundary = corners(weights)
        checked = 0
        for pair in product(rows, repeat=2):
            s, b = mix(weights, pair)
            assert distance_to_corners(b, boundary) <= 2 * s
            if weights == same:
                assert s + abs(b - F(1, 2)) >= F(1, 4)
            checked += 1
        counts[label] = checked
    assert corners(same) == {-1, 0, 1}
    assert corners(skew) == {-1, F(-1, 3), F(1, 3), 1}

    thirds = (F(1, 3),) * 3
    assert corners(thirds) == {-1, F(-1, 3), F(1, 3), 1}
    ray = tuple(write(F(1), F(2) ** step) for step in range(2, 24))
    sharp_errors = []
    for toward_positive in ray:
        s, b = mix(same, (write(F(1), F(1)), toward_positive))
        sharp_errors.append(s + abs(b - F(1, 2)) - F(1, 4))
    assert all(x > y > 0 for x, y in zip(sharp_errors, sharp_errors[1:]))
    assert sharp_errors[-1] < F(1, 1_000_000)
    for k in range(41):
        b = F(k, 20) - 1
        weights = ((1 + b) / 2, (1 - b) / 2)
        assert mix(weights, ((F(0), F(1)), (F(0), F(-1)))) == (0, b)

    print(json.dumps({
        "varying_weight_targets": 41,
        "equal_weight_limit_ray_steps": len(sharp_errors),
        "equal_weight_limit_error_below_one_millionth": True,
        "one_head_rational_rows": len(rows),
        "two_head_rational_rows_per_arm": counts,
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
