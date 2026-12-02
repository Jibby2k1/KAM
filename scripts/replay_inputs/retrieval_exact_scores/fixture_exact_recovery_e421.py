"""Fraction arithmetic and independent signed determinant cases for the exact fitter."""
from fractions import Fraction
from itertools import permutations
import json
from math import prod
from random import Random

import numpy as np

from exact_recovery_e421 import PRIME, determinant_mod, matmul_exact, rank_certificate, solve_exact


def brute_determinant(rows):
    d = len(rows)
    return sum((-1)**sum(p[a] > p[b] for a in range(d) for b in range(a+1, d)) *
               prod(int(rows[r][c]) for r, c in enumerate(p))
               for p in permutations(range(d)))


def rational_solve(x, y):
    work = [[Fraction(int(v)) for v in row] + [Fraction(int(target))]
            for row, target in zip(x, y)]
    n = len(work)
    for j in range(n):
        pivot = next(i for i in range(j, n) if work[i][j])
        work[j], work[pivot] = work[pivot], work[j]
        work[j] = [a / work[j][j] for a in work[j]]
        for i in range(n):
            if i != j:
                work[i] = [a - work[i][j] * b for a, b in zip(work[i], work[j])]
    return tuple(row[-1] for row in work)


def rejected(fn, message):
    try:
        fn()
    except ValueError as exc:
        assert message in str(exc), str(exc)
        return
    raise AssertionError(f"Expected failure containing {message}")


def main():
    rng = Random(421031)
    checked = 0
    for dimension in (2, 3, 4):
        while checked < 32*(dimension-1):
            integer = lambda: rng.randint(-8, 8)
            x = np.array([[integer() for j in range(dimension)] for i in range(dimension*2)],
                         dtype=np.int64)
            try:
                rows, det = rank_certificate(x)
            except ValueError:
                continue
            expected = np.array([integer() for j in range(dimension)], dtype=np.int64)
            y = np.array([sum(int(a)*int(b) for a,b in zip(row, expected)) for row in x],
                         dtype=np.int64)
            assert brute_determinant(x[rows]) % PRIME == det != 0
            fractions = rational_solve(x[rows], y[rows])
            assert tuple(int(a) for a in solve_exact(x, y)) == fractions == tuple(expected)
            checked += 1

    crossed = np.array([2, -3, 5, 7], dtype=np.int64)
    opposite = crossed * np.array([1, -1, -1, 1], dtype=np.int64)
    design = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [2, 0, 0, -1]],
                      dtype=np.int64)
    assert list(matmul_exact(design, crossed)) == list(matmul_exact(design, opposite)) == [2, 7, -3]
    support = np.array([True, False, False, True])
    rows, _ = rank_certificate(design[:, support])
    assert tuple(solve_exact(design[:, support], matmul_exact(design, crossed))) == (2, 7)
    assert rational_solve(design[rows][:, support], matmul_exact(design, crossed)[rows]) == (2, 7)
    assert tuple(crossed[~support]) == tuple(-opposite[~support]) == (-3, 5)
    assert determinant_mod(np.array([[1, 2], [2, 4]],dtype=np.int64)) == 0

    rejected(lambda: rank_certificate(design), "full-column search")
    rejected(lambda: rank_certificate(np.array([[PRIME, 0], [0, 1]], dtype=np.int64)),
             "dependent columns")
    rejected(lambda: solve_exact(np.array([[2],[2]], dtype=np.int64), np.array([1,1], dtype=np.int64)),
             "failed exact")
    rejected(lambda: solve_exact(np.array([[1],[1]], dtype=np.int64), np.array([1,2], dtype=np.int64)),
             "failed exact")
    rejected(lambda: matmul_exact(np.array([[2**62]], dtype=np.int64), np.array([8], dtype=np.int64)),
             "could overflow")
    print(json.dumps({"independent_rational_solutions_and_modular_determinants": checked,
                      "rejected_design_shape_modular_rank_fractional_inconsistent_or_overflow": 5,
                      "nonzero_diagonal_rank_and_exact_opposite_hidden_coefficients": True},
                     sort_keys=True))


if __name__ == "__main__":
    main()
