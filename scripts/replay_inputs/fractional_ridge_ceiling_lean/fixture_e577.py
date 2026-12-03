"""Exact standalone rational checks for the E577 fractional ridge certificate."""

from fractions import Fraction as Q
from itertools import product
import json
from random import Random


def dot(a, b):
    return sum(u * v for u, v in zip(a, b, strict=True))


def solve(matrix, rhs):
    rows = [list(a) + [b] for a, b in zip(matrix, rhs, strict=True)]
    for j in range(len(rows)):
        pivot = next(i for i in range(j, len(rows)) if rows[i][j])
        rows[j], rows[pivot] = rows[pivot], rows[j]
        s = rows[j][j]
        rows[j] = [x / s for x in rows[j]]
        for i, row in enumerate(rows):
            if i != j:
                s = row[j]
                rows[i] = [x - s * y for x, y in zip(row, rows[j], strict=True)]
    vector = tuple(row[-1] for row in rows)
    assert tuple(dot(row, vector) for row in matrix) == tuple(rhs)
    return vector


def precision(h0, a, x):
    return tuple(tuple(h0[i][j] + sum(w * p[i] * p[j] for p, w in zip(a, x, strict=True))
                       for j in range(len(h0))) for i in range(len(h0)))


def bilinear(M, x, y):
    return dot(x, (dot(row, y) for row in M))


def total_residual(h, b):
    return sum(dot(t, solve(h, t)) for t in b)


def certificate(h0, a, b, z, strata, quotas):
    p = tuple(sum(dot(ai, t)**2 for t in z) for ai in a)
    scale = sum(2 * dot(t, v) - bilinear(h0, v, v) for t, v in zip(b, z, strict=True))
    top_mass = sum(sum(sorted((p[i] for i in group), reverse=True)[:quota])
                   for group, quota in zip(strata, quotas, strict=True))
    return total_residual(h0, b) - scale + top_mass, top_mass, p


def exact_check(h0, a, b, strata, quotas, x, z, feasible):
    h = precision(h0, a, x)
    z_exact = tuple(solve(h, t) for t in b)
    baseline = total_residual(h0, b)
    gx = baseline - total_residual(h, b)
    bound, top_mass, p = certificate(h0, a, b, z, strata, quotas)
    tangent, top_exact, p_exact = certificate(h0, a, b, z_exact, strata, quotas)
    diffs = [tuple(u - v for u, v in zip(r, t)) for r, t in zip(z, z_exact)]
    energy_error = sum(bilinear(h, d, d) for d in diffs)
    assert bound - gx == energy_error + top_mass - dot(x, p)
    assert energy_error >= 0 and tangent == gx + top_exact - dot(x, p_exact)
    max_linear = None
    for y in feasible:
        gy = baseline - total_residual(precision(h0, a, y), b)
        assert gy <= bound and gy <= gx + dot(tuple(v - u for u, v in zip(x, y)), p_exact)
        val = dot(y, p)
        max_linear = val if max_linear is None else max(max_linear, val)
    assert max_linear == top_mass
    return gx, bound, energy_error, tangent


def conditioned_gram_check(h0, a, b, x):
    """Independent candidate-space computation without a tensor feature lift."""
    ka = tuple(solve(h0, ai) for ai in a)
    K = tuple(tuple(dot(ai, v) for v in ka) for ai in a)
    cross = tuple(tuple(dot(t, v) for v in ka) for t in b)
    system = tuple(tuple(Q(i == j) + kij * x[j] for j, kij in enumerate(row))
                   for i, row in enumerate(K))
    us = tuple(solve(system, c) for c in cross)
    hx = precision(h0, a, x)
    assert us == tuple(tuple(dot(ai, solve(hx, t)) for ai in a) for t in b)
    expected = sum(sum(v * w * x[i] for i, (v, w) in enumerate(zip(ut, c)))
                   for ut, c in zip(us, cross))
    assert expected == total_residual(h0, b) - total_residual(hx, b)


def condensed_trial_check(h0, a, b, coefficients, strata, quotas):
    ca = tuple(solve(h0, ai) for ai in a)
    cb = tuple(solve(h0, bt) for bt in b)
    K = tuple(tuple(dot(ai, v) for v in ca) for ai in a)
    B = tuple(tuple(dot(ai, w) for ai in a) for w in cb)
    z = tuple(tuple(w[r] - sum(d * v[r] for d, v in zip(ds, ca, strict=True))
                    for r in range(len(h0))) for w, ds in zip(cb, coefficients, strict=True))
    true_upper, true_mass, true_p = certificate(h0, a, b, z, strata, quotas)
    differences = tuple(tuple(c - dot(row, ds) for c, row in zip(t, K, strict=True))
                        for t, ds in zip(B, coefficients, strict=True))
    p = tuple(sum(v * v for v in per_candidate) for per_candidate in zip(*differences))
    top_mass = sum(sum(sorted((p[i] for i in group), reverse=True)[:q])
                   for group, q in zip(strata, quotas, strict=True))
    assert p == true_p and top_mass == true_mass
    assert true_upper == sum(bilinear(K, d, d) for d in coefficients) + top_mass


def quotas_grid(strata, quotas, denominator, count):
    fibers = [tuple(choice for choice in product(range(denominator + 1), repeat=len(g))
                    if sum(choice) == denominator * q) for g, q in zip(strata, quotas)]
    for group_values in product(*fibers):
        weights = [Q(0)] * count
        for group, values in zip(strata, group_values):
            for i, value in zip(group, values):
                weights[i] = Q(value, denominator)
        yield tuple(weights)


def examples():
    a = ((Q(1), Q(0)), (Q(1), Q(0)), (Q(0), Q(1)), (Q(0), Q(1)))
    b = (a[0], a[2])
    eye = ((Q(1), Q(0)), (Q(0), Q(1)))
    strata, quotas = ((0, 1, 2, 3),), (1,)
    x = (Q(1, 4),) * 4
    z_approx = ((Q(1, 2), Q(0)), (Q(0), Q(1, 2)))
    grid = list(quotas_grid(strata, quotas, 4, len(a)))
    g, approximate_ceiling, solve_error, exact_ceiling = exact_check(eye, a, b, strata, quotas, x, z_approx, grid)
    conditioned_gram_check(eye, a, b, x)
    r0 = total_residual(eye, b)
    whole = r0 - total_residual(precision(eye, a, (Q(1),) * 4), b)
    integer = max(r0 - total_residual(precision(eye, a, s), b)
                  for s in quotas_grid(strata, quotas, 1, len(a)))
    # H0=I, K has duplicate rows (so global ell=0), and quantity of slots is one.
    spectral_quota = max(sum(dot(t, ai)**2 for t in b) for ai in a)
    assert integer == Q(1, 2) and exact_ceiling == g == Q(2, 3)
    assert approximate_ceiling == Q(3, 4) and solve_error == Q(1, 12)
    assert whole == Q(4, 3) and spectral_quota == 1
    assert integer < exact_ceiling < approximate_ceiling < min(spectral_quota, whole)
    return {"exact_integer_optimum": str(integer), "exact_fractional_optimum": str(exact_ceiling),
            "integrality_gap": str(exact_ceiling - integer), "e561_separable_ceiling": str(spectral_quota),
            "e561_full_pool_ceiling": str(whole), "imperfect_trial_ceiling": str(approximate_ceiling),
            "imperfect_trial_solve_error": str(solve_error)}


def generated():
    rng = Random(577093)
    rows = checks = 0
    for k in range(48):
        h0 = ((Q(k % 3 + 1), Q(1, 4)), (Q(1, 4), Q(k % 5 + 1)))
        p = 4 + k % 2
        a = tuple(tuple(Q(rng.randrange(-3, 4), 2) for _ in range(2)) for _ in range(p))
        b = tuple(tuple(Q(rng.randrange(-4, 5), 3) for _ in range(2)) for _ in range(k % 3 + 1))
        groups = (tuple(range(p - 2)), (p - 2, p - 1), ())
        quota = (1, k % 3, 0)
        feasible = list(quotas_grid(groups, quota, 3, p))
        x = rng.choice(feasible)
        z = tuple(tuple(Q(rng.randrange(-4, 5), 5) for _ in range(2)) for _ in b)
        exact_check(h0, a, b, groups, quota, x, z, feasible)
        conditioned_gram_check(h0, a, b, x)
        ds = tuple(tuple(Q(rng.randrange(-4, 5), 7) for _ in range(p)) for _ in b)
        condensed_trial_check(h0, a, b, ds, groups, quota)
        rows += 1
        checks += len(feasible)
    return {"configurations": rows, "exact_grid_comparisons": checks, "exact_gram_replays": rows, "exact_condensed_trial_replays": rows}


if __name__ == "__main__":
    print(json.dumps({"study": "e577-fractional-ridge-ceiling", "arithmetic": "exact rational",
                      "named": examples(), "generated": generated()}, indent=2, sort_keys=True))
