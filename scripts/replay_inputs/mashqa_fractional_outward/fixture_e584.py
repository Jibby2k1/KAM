"""Generated-only exact-rational and outward-rounding checks for E584."""

from argparse import ArgumentParser
from fractions import Fraction as Q
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from outward import dot_interval, exact, raw_tensor_gram, schur_enclosure
from owner_e584 import E569_SAFE, bind_e569, previous_census
from witness import analyze_moment, enclosed_trial


def mul(A, B):
    return [[sum(x * y for x, y in zip(row, col, strict=True))
             for col in zip(*B, strict=True)] for row in A]


def solve(matrix, rhs):
    augmented = [list(r) + [y] for r, y in zip(matrix, rhs, strict=True)]
    for c in range(len(rhs)):
        p = next(i for i in range(c, len(rhs)) if augmented[i][c])
        augmented[c], augmented[p] = augmented[p], augmented[c]
        factor = augmented[c][c]
        augmented[c] = [x / factor for x in augmented[c]]
        for i, row in enumerate(augmented):
            if i != c:
                factor = row[c]
                augmented[i] = [a - factor * b for a, b in zip(row, augmented[c], strict=True)]
    return [r[-1] for r in augmented]


def rationals(x):
    return [[Q(float(y)) for y in r] for r in x]


def contains(interval, value):
    return Q(float(interval[0])) <= value <= Q(float(interval[1]))


def matrix_contains(interval, array):
    return all(contains((interval[0][i, j], interval[1][i, j]), val)
               for i, row in enumerate(array) for j, val in enumerate(row))


def fixed_dot_checks():
    tests = [
        (np.array([[1e8, 1e-14, -1e8], [0.1, -0.1, 2**-55]]), np.ones((3, 1))),
        (np.array([[2.0**46, 2**-60, -2.0**46]]), np.ones((3, 1))),
        (np.array([[0.1, -0.4, 0.5], [0.25, 0, .1]]), np.array([[.35, -.25], [.05, .56], [.13, .25]])),
        (np.array([[2.0**-300, -2.0**-300]]), np.ones((2, 1))),
        (np.full((1, 2048), -2.0**10), np.full((2048, 1), -2.0**10)),
    ]
    for a, b in tests:
        assert matrix_contains(dot_interval(a, b), mul(rationals(a), rationals(b)))
    return len(tests)


def exact_schur(x, y, raw, anchors, lam):
    a, b = rationals(x), rationals(y)
    A, B = mul(a, list(zip(*a))), mul(b, list(zip(*b)))
    L = [[u * v for u, v in zip(r, s, strict=True)] for r, s in zip(A, B, strict=True)]
    R = [[L[i][j] + (Q(lam) if i == j else 0) for j in range(anchors)] for i in range(anchors)]
    tail = range(anchors, len(x))
    Y = {j: solve(R, [L[i][j] for i in range(anchors)]) for j in tail}
    conditional = [[L[i][j] - sum(L[i][h] * Y[j][h] for h in range(anchors))
                    for j in tail] for i in tail]
    bounds, _ = schur_enclosure(raw, raw_tensor_gram(x, y), anchors, lam)
    assert matrix_contains(bounds, conditional)
    return conditional, bounds


def exact_trial(K, cross, D, groups, ridge):
    res = mul(K, D)
    m = len(cross[0])
    energy = sum(u*v for r, s in zip(D, res, strict=True) for u,v in zip(r,s,strict=True)) / m
    q = [sum((a-b)**2 for a,b in zip(r,s,strict=True)) / m
         for r,s in zip(cross, res, strict=True)]
    top = sum(sum(sorted((q[int(i)] for i in rows), reverse=True)[:quota]) for rows, quota in groups)
    return energy + top / ridge


def uncertain_condensed():
    rng = np.random.default_rng(584137)
    total = 0
    for k in range(24):
        na, nc = (2 + k % 3), 4
        n = na + nc + 2
        x = rng.integers(-9, 10, size=(n, 4)).astype(np.float64) / 17.0
        y = rng.integers(-9, 10, size=(n, 3)).astype(np.float64) / 19.0
        lam = (2.0 ** -10 if k % 2 else 0.25)
        raw = (x @ x.T) * (y @ y.T)
        certified, bounds = exact_schur(x, y, raw, na, lam)
        R = raw[:na, :na] + lam*np.eye(na)
        c_nom = raw[na:, na:] - raw[na:, :na] @ np.linalg.solve(R, raw[:na, na:])
        K = c_nom[:nc, :nc]
        B = c_nom[nc:, :nc].T
        K_exact = [row[:nc] for row in certified[:nc]]
        B_exact = [[certified[j][i] for j in range(nc, nc+2)] for i in range(nc)]
        from outward import radius_at
        rk = np.max(radius_at(tuple(v[:nc, :nc] for v in bounds), K), axis=1)
        rb = radius_at(tuple(v[nc:, :nc].T for v in bounds), B)
        scheme = ((np.array([0, 1, 2]), 2), (np.array([3]), 1))
        for _ in range(3):
            D = rng.integers(-9, 10, size=B.shape).astype(np.float64) / 31.0
            expected = exact_trial(K_exact, B_exact, rationals(D), scheme, Q(lam))
            actual = enclosed_trial(K, B, rk, rb, D, scheme, lam)
            assert contains(actual, expected)
            total += 1
    return total


def optimization_examples():
    ridge = 1.0
    K = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.float64)
    B = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float64)
    m = analyze_moment(K, B, exact(K), exact(B), (0,) * 4, {0: 1}, ridge, 0.25,
                       deadline=perf_counter()+20)
    assert m["fractional_uniform_lower"] <= 1/3 <= m["smallest_outward_upper"]
    assert m["fractional_optimum_enclosure_width"] < 1e-7
    assert contains(m["trial_intervals"]["all_candidate_trial"], Q(2, 3))
    assert contains(m["trial_intervals"]["zero_trial_separable"], Q(1, 2))
    assert m["fractional_lower_already_reaches_reported_hash_plus_002"]

    K = np.eye(3)
    B = np.array([[1.0], [0.25], [0.125]])
    q = analyze_moment(K, B, exact(K), exact(B), (0,) * 3, {0: 1}, ridge, .48,
                       deadline=perf_counter()+20)
    assert q["smallest_outward_upper"] >= .5
    assert q["trial_intervals"]["smoothed_trial"][1] < q["trial_intervals"]["uniform_fractional_trial"][1] - 0.04
    return {"fractional_absolute_gap_checked": True, "smoothed_dual_improved_nonuniform_trial": True,
            "full_pool_and_zero_trial_cross_checked": True, "exact_quota_optimum_means": ["1/3", "1/2"]}


def full_shape_smoke():
    from collections import Counter

    rng = np.random.default_rng(584211)
    na, n, m = 235, 849, 128
    dim = na + n + 2*m
    x = rng.integers(-4, 5, size=(dim, 4)).astype(np.float64) / 32
    y = rng.integers(-4, 5, size=(dim, 3)).astype(np.float64) / 32
    gram = (x @ x.T) * (y @ y.T)
    ridge = 2.0**-10
    bound, _ = schur_enclosure(gram, raw_tensor_gram(x, y), na, ridge)
    E = gram[:na, na:]
    S = gram[na:, na:] - E.T @ np.linalg.solve(gram[:na, :na] + ridge*np.eye(na), E)
    K = (S[:n, :n] + S[:n, :n].T) / 2
    strata = [i % 117 for i in range(n)]
    quotas = dict(Counter(strata[:261]))
    reports = []
    for i in range(2):
        sl = slice(n + i*m, n + (i+1)*m)
        cross = S[sl, :n].T
        result = analyze_moment(K, cross, tuple(v[:n, :n] for v in bound),
                                tuple(v[sl, :n].T for v in bound), strata, quotas, ridge, 0.0,
                                deadline=perf_counter()+60)
        assert result["target_directions"] == m
        assert result["max_candidate_gram_radius"] < 1e-6
        assert result["fractional_uniform_lower"] <= result["smallest_outward_upper"]
        reports.append(result)
    assert reports[0]["smallest_outward_upper"] != reports[1]["smallest_outward_upper"]
    return {"anchors": na, "candidates": n, "targets_per_moment": m, "quota_slots": sum(quotas.values()),
            "separate_two_moment_outputs": True}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--e569-source", type=Path, required=True)
    p.add_argument("--e569-safe", type=Path, required=True)
    p.add_argument("--full-shape", action="store_true")
    args = p.parse_args()
    parent, _ = bind_e569(args.e569_source)
    from hashlib import sha256
    raw = args.e569_safe.read_bytes()
    assert sha256(raw).hexdigest() == E569_SAFE
    previous_census(json.loads(raw), parent)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        out = {"exact_dot_fixtures": fixed_dot_checks(), "certified_schur_and_trial_checks": uncertain_condensed(),
               "optimization": optimization_examples(), "pinned_e569_safe_and_source_verified": True,
               "protected_inputs_opened": False}
        if args.full_shape:
            out["large_generated_smoke"] = full_shape_smoke()
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
