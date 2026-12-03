"""Independent exact checks of the score-to-write identities on finite banks."""

from fractions import Fraction as F
from itertools import product
import json


def expectation(p, values):
    return sum((pi * vi for pi, vi in zip(p, values, strict=True)), F())


def pair(p, left, right):
    return expectation(p, [a * b for a, b in zip(left, right, strict=True)])


def center(p, values):
    center_value = expectation(p, values)
    return [v - center_value for v in values]


def gram(p, columns):
    return [[pair(p, left, right) for right in columns] for left in columns]


def line(alpha, beta, left, right):
    return [alpha * a + beta * b for a, b in zip(left, right, strict=True)]


counts = {"weighted_adjoint": 0, "covariance": 0, "restricted_gram": 0,
          "linear_congruence": 0, "finite_remainder": 0}
for w in product(range(1, 5), repeat=3):
    p = [F(i, sum(w)) for i in w]
    values = [[F(3), F(-2), F(7, 2)], [F(2), F(8, 3), F(-1)]]
    v = [center(p, column) for column in values]
    G = gram(p, v)
    for j, k in product(range(2), repeat=2):
        assert G[j][k] == pair(p, values[j], values[k]) - expectation(p, values[j]) * expectation(p, values[k])
        counts["covariance"] += 1
    key = center(p, [F(1), F(-1), F(3, 2)])
    a = [line(pair(p, column, key) / pair(p, key, key), 0, key, key) for column in v]
    r = [line(1, -1, column, proj) for column, proj in zip(v, a, strict=True)]
    A, R = gram(p, a), gram(p, r)
    h = center(p, [F(1, 4), F(-2, 3), F(2)])
    for coeff in [(F(2), F(-3)), (F(-1, 4), F(5, 3))]:
        adj = line(*coeff, *v)
        assert sum(coeff[j] * pair(p, v[j], h) for j in range(2)) == pair(p, h, adj)
        counts["weighted_adjoint"] += 1
        adj_r = line(*coeff, *r)
        for j, k in product(range(2), repeat=2):
            assert pair(p, a[j], r[k]) == 0
            assert G[j][k] == A[j][k] + R[j][k]
            assert pair(p, adj_r, v[j]) == sum(coeff[m] * R[j][m] for m in range(2))
            counts["restricted_gram"] += 1
    L = [[F(1, 2), F(1, 3)], [F(-3, 2), F(2)]]
    applied = gram(p, [line(*row, *v) for row in L])
    for j, k in product(range(2), repeat=2):
        assert applied[j][k] == sum(L[j][n] * G[n][m] * L[k][m]
                                    for n, m in product(range(2), repeat=2))
        counts["linear_congruence"] += 1

    # The remainder identity is algebraic in the multipliers. Positive
    # rational stand-ins let the two expressions be checked exactly.
    for q, t in [([F(1, 3), F(2), F(4, 5)], F(1, 4)),
                 ([F(4), F(5, 7), F(3)], F(-2, 3))]:
        Z = expectation(p, q)
        remainder = [qi - 1 - t * hi for qi, hi in zip(q, h, strict=True)]
        for column, centered in zip(values, v, strict=True):
            tangent = pair(p, h, centered)
            observed = pair(p, column, q) / Z - expectation(p, column)
            assert observed - t * tangent == pair(p, centered, remainder) / Z + (t / Z - t) * tangent
            counts["finite_remainder"] += 1

print(json.dumps(counts, sort_keys=True, separators=(",", ":")))
