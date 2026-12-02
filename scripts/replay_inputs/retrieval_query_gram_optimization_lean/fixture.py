"""Rational replay of template gradient mixing and the Adam leakage envelope."""
from fractions import Fraction as F
import json
from random import Random


def mul(a, b):
    return [[sum(x * y for x, y in zip(row, col, strict=True)) for col in zip(*b, strict=True)] for row in a]


def trans(a):
    return [list(col) for col in zip(*a, strict=True)]


def sub_step(a, b, step):
    return [[x - step * y for x, y in zip(ar, br, strict=True)] for ar, br in zip(a, b, strict=True)]


def inverse(a):
    width = len(a)
    rows = [list(row) + [F(i == j) for j in range(width)] for i, row in enumerate(a)]
    for col in range(width):
        pivot = next(i for i in range(col, width) if rows[i][col])
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [v / scale for v in rows[col]]
        for i, row in enumerate(rows):
            if i != col:
                rows[i] = [v - row[col] * ref for v, ref in zip(row, rows[col], strict=True)]
    return [row[width:] for row in rows]


def inner(a, b):
    return sum(x * y for ar, br in zip(a, b, strict=True) for x, y in zip(ar, br, strict=True))


def direction(eta, eps, grad):
    return eta * abs(grad) / (abs(grad) + eps)


rng = Random(444013)
checks = 0
for trial in range(64):
    width, columns = 2 + trial % 4, 1 + trial % 5
    denom = 1 + trial % 3
    def matrix(rows, cols):
        return [[F(rng.randint(-6, 6), denom) for _ in range(cols)] for _ in range(rows)]
    square = matrix(width, width)
    for i in range(width):
        square[i][i] = 1 + abs(square[i][i])
        square[i][i+1:] = [F(0)] * (width-i-1)
    edge = matrix(width, 2)
    q = [row + extra for row, extra in zip(square, edge, strict=True)]
    w = matrix(width+2, columns)
    g = matrix(width, columns)
    displacement = matrix(width+2, columns)
    gram = mul(q, trans(q))
    lift = mul(trans(q), inverse(gram))
    assert mul(q, lift) == [[F(i == j) for j in range(width)] for i in range(width)]
    assert inner(g, mul(q, displacement)) == inner(mul(trans(q), g), displacement)
    step = F(1 + trial % 9, 13)
    assert mul(q, sub_step(w, mul(trans(q), g), step)) == sub_step(mul(q, w), mul(gram, g), step)
    assert mul(q, sub_step(w, mul(lift, g), step)) == sub_step(mul(q, w), g, step)
    checks += 4

q = [[F(1), F(0)], [F(1), F(1)]]
y = [[F(1)], [F(0)]]
w = [[F(1, 8)], [F(0)]]
eta = F(1, 4)
plain = mul(q, sub_step(w, mul(trans(q), y), eta))
lifted = mul(q, sub_step(w, mul(inverse(q), y), eta))
assert plain[1][0] == F(-1, 8) and lifted[1][0] == F(1, 8)
adam = 0
for epsilon in (F(1, 10**8), F(1, 64), F(1, 3)):
    for ratio in (F(0), F(1, 1024), F(1, 2), F(1), F(2), F(9), F(1024)):
        grad = epsilon * ratio
        eta = F(1, 100)
        delta = 2 * grad
        assert (direction(eta, epsilon, grad) > eta/2) == (ratio > 1)
        assert direction(eta, epsilon, -grad) <= direction(eta, epsilon, delta)
        assert direction(eta, epsilon, delta) == eta * delta / (delta + epsilon)
        adam += 3
print(json.dumps({'random_catalogs': 64, 'exact_matrix_checks': checks, 'exact_adam_checks': adam,
                  'held_start': '1/8', 'held_ordinary_after': '-1/8', 'held_lifted_after': '1/8'}, sort_keys=True))
