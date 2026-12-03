"""Independently verify rational reference/audit gains and exact bounds."""

from fractions import Fraction as Q
from itertools import product
import json


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def apply(a, x):
    return tuple(dot(row, x) for row in a)


def diff(x, y):
    return tuple(a - b for a, b in zip(x, y))


def run():
    grid = (Q(-1), Q(-1, 2), Q(0), Q(1, 2), Q(1))
    rosters = 0
    matrices = (tuple(tuple(grid[(i + offset) % len(grid)] for i in range(2)) for offset in (a, b))
                for a, b in product(range(len(grid)), repeat=2))
    for a in matrices:
        safe_squared_bound = sum(x * x for row in a for x in row)
        for x0, x1, y0, y1 in product(grid, repeat=4):
            x, y = (x0, x1), (y0, y1)
            if dot(x, x) > 1 or dot(y, y) > 1:
                continue
            d = diff(x, y)
            contrast = dot(x, apply(a, x)) - dot(y, apply(a, y))
            assert contrast == dot(d, apply(a, x)) + dot(y, apply(a, d))
            assert contrast * contrast <= 4 * safe_squared_bound * dot(d, d)
            rosters += 1
    y_axis, x_axis = (Q(0), Q(1)), (Q(1), Q(0))
    preference = ((1, 0), (0, -1))
    assert dot(x_axis, apply(preference, x_axis)) == -dot(y_axis, apply(preference, y_axis)) == 1
    for denominator in range(1, 257):
        epsilon = Q(1, denominator)
        assert (1 - (1 - epsilon) ** 2) / epsilon == 2 - epsilon
    return {'exact_operator_and_target_pairs': rosters, 'sharpness_steps': 256,
            'reference_order_can_reverse': True, 'no_native_source': True}


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True))
