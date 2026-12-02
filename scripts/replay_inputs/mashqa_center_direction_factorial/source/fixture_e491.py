"""Cross-check integer mixtures with an independent rational implementation."""

from fractions import Fraction
from itertools import product
import json
from random import Random

import numpy as np

from factorial_e491 import summarize, trial


def reference(rows, gold):
    fractions = [[Fraction(float(v)) for v in row] for row in rows]
    out = []
    for direction, center in product((0, 2), repeat=2):
        a, b = [], []
        for i in range(len(rows[0])):
            difference = (fractions[direction][i] - fractions[direction + 1][i]) / 2
            midpoint = (fractions[center][i] + fractions[center + 1][i]) / 2
            a.append(midpoint + difference)
            b.append(midpoint - difference)
        forward, backward = tuple(sorted(range(len(x)), key=lambda i: (-x[i], i)) for x in (a, b))
        left, right = gold
        strict = all(a[i] > a[j] for i in left-right for j in right-left) and all(b[j] > b[i] for i in left-right for j in right-left)
        both = left <= set(forward[:5]) and right <= set(backward[:5])
        complete = (int(left <= set(forward[:5])) + int(right <= set(backward[:5]))) / 2
        out.append(((strict, complete, both, strict and both), (forward, backward)))
    return out


def cross_check(x, gold):
    values, ranks, signs = trial(x, gold)
    alt = reference(x, gold)
    assert values.tolist() == [list(item[0]) for item in alt]
    assert ranks == [item[1] for item in alt]
    for i, row in ((0, 0), (3, 2)):
        independent = [sorted(range(len(vector)), key=lambda j: (-float(vector[j]), j)) for vector in x[row:row+2]]
        assert ranks[i] == tuple(independent)
    return values, signs


def main():
    c0, c1 = np.array([0., 0., 2.]), np.array([0., 2., 0.])
    d0, d1 = np.array([0., 1., 3.]), np.array([0., 3., 1.])
    gold = ({1, 2}, {0})
    rows = (c0+d0, c0-d0, c1+d1, c1-d1)
    assert cross_check(rows, gold)[0][:, 0].tolist() == [1., 0., 0., 1.]
    expanded = tuple(np.append(row, [100.] * 5) for row in rows)
    assert cross_check(expanded, gold)[0][0].tolist() == [1., 0., 0., 0.]
    tiny = np.nextafter(0., 1.)
    assert cross_check(([tiny, 0.], [0., tiny], [0., 0.], [0., 0.]), ({0}, {1}))[1] == (1, 0)
    rng = Random(491031)
    for _ in range(2048):
        inputs = [[rng.randrange(-16, 17) / (2 ** rng.randrange(0, 8)) for _ in range(9)] for _ in range(4)]
        cross_check(inputs, ({0, 1, 3, 7}, {2, 3, 5, 6}))
    fake = np.zeros((2, 4, 4, 3, 2))
    for arm in range(2):
        fake[arm, 3, 0] = 1
    direction = np.ones((2, 2, 3, 2), dtype=np.int8)
    summary = summarize(fake, direction, np.array([True, True]), draws=128)
    assert summary['arms']['balanced']['effects_points']['center']['strict_exclusive']['paired_95'] == [50, 50]
    assert summary['arms']['balanced']['effects_points']['interaction']['strict_exclusive']['paired_95'] == [100, 100]
    assert summary['arms']['balanced']['strict_patterns_cell_order'] == {'0001': 6}
    print(json.dumps({'generated_only': True, 'exact_fraction_cross_checks': 2051, 'strict_checkerboard': True,
                      'strict_without_complete_example': True, 'subnormal_preserved': True,
                      'bootstrap_additivity_and_pattern_fixture': True}, sort_keys=True))


if __name__ == '__main__':
    main()
