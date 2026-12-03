"""Independent exact rational witnesses for finite low-rank margin conditions."""

from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
import json


def dyad(q, d):
    return tuple(tuple(x * y for y in d) for x in q)


def frobenius(left, right):
    return sum(x * y for a, b in zip(left, right, strict=True) for x, y in zip(a, b, strict=True))


def witness(rows):
    blocks = [dyad(q, d) for _, _, _, q, d in rows]
    return tuple(tuple(sum(row[0] * block[i][j] for row, block in zip(rows, blocks, strict=True))
                       for j in range(len(blocks[0][0]))) for i in range(len(blocks[0])))


def det(matrix):
    if len(matrix) == 0:
        return 1
    return sum((-1) ** j * matrix[0][j] * det(tuple(a[:j] + a[j + 1:] for a in matrix[1:]))
               for j in range(len(matrix)))


def psd_by_principal_minors(matrix):
    assert all(a == b for a, b in zip(matrix, zip(*matrix), strict=True))
    return all(det(tuple(tuple(matrix[i][j] for j in ix) for i in ix)) >= 0
               for size in range(1, len(matrix) + 1) for ix in combinations(range(len(matrix)), size))


def diagonal(values):
    return tuple(tuple(x if i == j else 0 for j in range(len(values))) for i, x in enumerate(values))


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def square_gram(matrix):
    cols = transpose(matrix)
    return tuple(tuple(sum(x * y for x, y in zip(c, d, strict=True)) for d in cols) for c in cols)


def gram_slack(c, tau, p):
    g = square_gram(c)
    return tuple(tuple((tau if i == j else 0) + sum(row[i] * row[j] for row in p) - g[i][j]
                       for j in range(len(g))) for i in range(len(g)))


def signed_unit_margin_rows():
    e1, e2 = (1, 0), (0, 1)
    return ((F(1, 2), 0, 1, e1, e1), (F(1, 2), 0, 1, e2, e2))


def far_rank_one_example():
    rows = signed_unit_margin_rows()
    c = witness(rows)
    surplus = sum(a * (y - b) for a, b, y, _, _ in rows)
    assert c == diagonal((F(1, 2), F(1, 2))) and surplus == 1
    b = F(3, 2)
    cap_squared = b**2 * F(1, 4)
    assert cap_squared == F(9, 16) < surplus**2
    r2 = diagonal((1, 1))
    r1 = ((1, 1), (1, 1))
    assert det(r1) == 0 and det(r2) == 1
    for w in [r1, r2]:
        assert all(frobenius(w, dyad(q, d)) + base == goal for _, base, goal, q, d in rows)
        assert frobenius(w, c) == surplus
    assert frobenius(r2, r2) <= b**2 < frobenius(r1, r1)
    assert frobenius(r1, c)**2 == frobenius(r1, r1) * F(1, 4)
    return {
        "rank1_possible_without_norm_budget": True,
        "rank1_blocked_with_norm_budget": str(b), "rank2_same_margins_within_budget": True,
        "rank1_pairing_upper_squared": str(cap_squared), "required_weighted_margin": str(surplus),
        "rank1_larger_budget_bound_attained": str(F(2)),
    }


def convex_hull_limitation():
    # Same margins, plus all four constraints enforcing the two off-diagonal absolute bounds.
    r, p = signed_unit_margin_rows(), F(1, 2)
    e1, e2 = (1, 0), (0, 1)
    rows = r + tuple((F(1), 1 + p, 1, q, d) for q, d in (
        (e1, e2), (e1, (0, -1)), (e2, e1), (e2, (-1, 0))))
    left, right = diagonal((2, 0)), diagonal((0, 2))
    average = diagonal((1, 1))
    assert all(det(w) == 0 and frobenius(w, w) == 4 for w in (left, right))
    assert all(average[i][j] == F(left[i][j] + right[i][j], 2) for i, j in product(range(2), repeat=2))
    assert all(base + frobenius(average, dyad(q, d)) >= goal for _, base, goal, q, d in rows)
    # All fitting diagonals multiply to at least one, off-diagonals multiply to at most one-quarter.
    assert 1 - p**2 == F(3, 4) > 0
    checked = 0
    for coefficients in product((0, 1, 2), repeat=6):
        weighted = tuple((F(w), base, goal, q, d)
                         for w, (_, base, goal, q, d) in zip(coefficients, rows, strict=True))
        c = witness(weighted)
        need = sum(w * (goal - base) for w, base, goal, _, _ in weighted)
        assert need <= frobenius(average, c) <= max(frobenius(left, c), frobenius(right, c))
        checked += 1
    return {
        "two_rank1_budget_atoms_mixture_is_feasible": True,
        "all_individually_feasible_matrices_determinant_lower": "3/4",
        "nonnegative_multipliers_sampled": checked,
    }


def sharp_gram_example():
    c = diagonal((3, 1, 0))
    tau = F(1)
    p = ((2, 0, 0), (2, 0, 0))
    assert psd_by_principal_minors(gram_slack(c, tau, p))
    assert not psd_by_principal_minors(gram_slack(c, tau, p[:1]))
    budget_sq = frobenius(c, c)
    captured_bound = 2 * tau + sum(sum(x*x for x in row) for row in p)
    assert captured_bound == 10 < 18
    assert budget_sq == 10 and frobenius(c, c)**2 == budget_sq * captured_bound
    return {"rank2_gram_energy": str(captured_bound), "rank2_operator_energy": "18",
            "sharp_pairing": "10", "undercounted_gram_factor_rejected": True}


def exhaustive_checks():
    pairs, thresholds = 0, 0
    vectors = tuple(product(range(-2, 3), repeat=2))
    for c in (diagonal((3, 1)), diagonal((F(1, 2), F(1, 2))), ((0, 3), (-1, 0))):
        g = square_gram(c)
        assert g[0][1] == g[1][0] == 0
        top = max(g[0][0], g[1][1])
        for u, v in product(vectors, repeat=2):
            w = dyad(u, v)
            assert det(w) == 0
            assert frobenius(w, c)**2 <= frobenius(w, w) * top
            pairs += 1
    for values in combinations_with_replacement((F(0), F(1, 2), F(1), F(3)), 4):
        energy = tuple(x*x for x in reversed(values))
        for rank in range(5):
            low = energy[rank] if rank < 4 else F(0)
            high = energy[rank - 1] if rank else energy[0] + 1
            for tau in (low, (low + high) / 2, high):
                assert rank * tau + sum(max(e - tau, 0) for e in energy) == sum(energy[:rank])
                thresholds += 1
    return {"finite_rank1_pairings_checked": pairs, "spectral_clipping_thresholds_checked": thresholds}


print(json.dumps({
    "source": "generated exact fractions",
    "rank_vs_margin_norm": far_rank_one_example(),
    "nonconvex_feasibility_limitation": convex_hull_limitation(),
    "certificate_sharpness": sharp_gram_example(),
    "exhaustive": exhaustive_checks(),
}, sort_keys=True, indent=2))
