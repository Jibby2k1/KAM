"""Exact weighted unit mode and its rotated output Gram."""

from fractions import Fraction as F
from itertools import product
import json


def inner(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def weighted(left, right):
    return inner(left, right) / 4


def combination(*terms):
    return tuple(sum(coeff * word for coeff, word in zip(terms[::2], words, strict=True))
                 for words in zip(*terms[1::2], strict=True))


big = tuple(map(F, (1, 1, -1, -1)))
small = tuple(map(F, (1, -1, 1, -1)))
nuisance = tuple(map(F, (1, -1, -1, 1)))
rotation_count = admitted_bounds = 0
for a, b, (c, s) in product(
        (F(1, 3), F(2, 3), F(5, 4)),
        (F(1, 10), F(1, 4)),
        ((F(1), F(0)), (F(3, 5), F(4, 5)), (F(5, 13), F(-12, 13)))):
    columns = [combination(c * a, big, -s * b, small), combination(s * a, big, c * b, small)]
    v = (c, s)
    lam = a * a
    G = [tuple(weighted(left, right) for right in columns) for left in columns]
    assert tuple(inner(row, v) for row in G) == tuple(lam * e for e in v)
    h = combination(c / a, columns[0], s / a, columns[1])
    assert h == big and sum(h) == 0 and weighted(h, h) == 1 and weighted(h, nuisance) == 0
    write = tuple(weighted(col, h) for col in columns)
    assert write == (a * c, a * s) and inner(write, write) == lam
    rotation_count += 1
    for alpha, beta, gamma in product(range(-3, 4), repeat=3):
        trial = combination(F(alpha, 3), big, F(beta, 3), small, F(gamma, 3), nuisance)
        if weighted(trial, trial) <= 1:
            out = tuple(weighted(col, trial) for col in columns)
            assert inner(out, out) <= lam
            admitted_bounds += 1

print(json.dumps({"exact_eigenmode_cases": rotation_count, "admissible_score_checks": admitted_bounds},
                 sort_keys=True, separators=(",", ":")))
