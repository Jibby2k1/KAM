"""Exact rational controls for the equal-weight two-head envelope."""

from fractions import Fraction as F
from itertools import product
import json


def softmax_write(exp_x: F, exp_y: F) -> tuple[F, F]:
    horizontal = exp_x + 1 / exp_x
    total = horizontal + exp_y + 1 / exp_y
    return horizontal / total, (exp_y - 1 / exp_y) / total


def lower_one(value: F) -> F:
    return (1 - value * value) / 2


def lower_two(value: F) -> F:
    return abs(value) * (1 - abs(value))


def lower_write(value: F) -> tuple[F, F]:
    if abs(value) == 1:
        return F(0), value
    return softmax_write(F(1), (1 + value) / (1 - value))


def average(left: tuple[F, F], right: tuple[F, F]) -> tuple[F, F]:
    return tuple((x + y) / 2 for x, y in zip(left, right, strict=True))


def main() -> None:
    exp_scores = [F(2) ** n for n in range(-4, 5)]
    rows = [softmax_write(ex, ey) for ex, ey in product(exp_scores, repeat=2)]
    for s, b in rows:
        assert abs(b) < 1 and lower_one(b) <= s < 1 - abs(b)
    for left, right in product(rows, repeat=2):
        s, b = average(left, right)
        assert abs(b) < 1 and lower_two(b) < s < 1 - abs(b)

    values = [F(j, 20) for j in range(-20, 21)]
    for value in values:
        sign = 1 if value >= 0 else -1
        assert lower_write(value) == (lower_one(value), value)
        nearest = average((F(0), F(sign)), lower_write(2 * value - sign))
        assert nearest == (lower_two(value), value)
    for b, other in product(values, repeat=2):
        assert abs(lower_two(b) - lower_two(other)) <= abs(b - other)

    split = 0
    for b in values[1:-1]:
        for k in range(1, 10):
            x = F(k, 10) * (1 - abs(b))
            s = (1 - b * b - x * x) / 2
            assert lower_two(b) < s < lower_one(b)
            assert average(lower_write(b + x), lower_write(b - x)) == (s, b)
            split += 1
    print(json.dumps({
        "one_head_rational_rows": len(rows),
        "two_head_rational_pairs": len(rows) ** 2,
        "boundary_targets_with_exact_sharp_distance": len(values),
        "lipschitz_pairs": len(values) ** 2,
        "constructive_strict_two_head_targets_below_one_head_floor": split,
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
