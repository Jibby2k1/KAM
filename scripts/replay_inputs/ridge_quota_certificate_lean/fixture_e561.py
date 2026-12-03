"""Independent exact rational replay for the quota-constrained ridge certificate."""

from fractions import Fraction as Q
from itertools import combinations, product
import json
from random import Random


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def solve(matrix, rhs):
    """Exact pivoted Gauss–Jordan, verified by direct multiplication."""
    rows = [list(row) + [value] for row, value in zip(matrix, rhs)]
    for c in range(len(rows)):
        pivot = next(i for i in range(c, len(rows)) if rows[i][c])
        rows[c], rows[pivot] = rows[pivot], rows[c]
        scale = rows[c][c]
        rows[c] = [value / scale for value in rows[c]]
        for i in range(len(rows)):
            if i != c:
                scale = rows[i][c]
                rows[i] = [a - scale * b for a, b in zip(rows[i], rows[c])]
    result = [row[-1] for row in rows]
    assert [dot(row, result) for row in matrix] == list(rhs)
    return result


def shifted_gram(rows, lam):
    return [[dot(a, b) + (lam if i == j else 0) for j, b in enumerate(rows)]
            for i, a in enumerate(rows)]


def dual_gain(gram, cross, indices, lam):
    block = [[gram[i][j] + (lam if i == j else 0) for j in indices] for i in indices]
    rhs = [[row[i] for i in indices] for row in cross]
    return sum(dot(b, solve(block, b)) for b in rhs)


def primal_gain(features, targets, indices, lam):
    """Reference via exact inverse in feature coordinates rather than candidate space."""
    subfeatures = [features[i] for i in indices]
    columns = [tuple(feature[i] for feature in subfeatures) for i in range(len(targets[0]))]
    precision = shifted_gram(columns, lam)
    return sum(dot(t, t) - lam * dot(t, solve(precision, t)) for t in targets)


def certificates(gram, cross, strata, quota, lam, ell, high):
    columns = [sum(t[i]**2 for t in cross) for i in range(len(gram))]
    top = tuple(i for group, count in zip(strata, quota)
                for i in sorted(group, key=lambda i: (-columns[i], i))[:count])
    mass = sum(columns[i] for i in top)
    upper = mass / (lam + ell)
    full = dual_gain(gram, cross, tuple(range(len(gram))), lam)
    best = None
    checked = 0
    for arr in product(*(combinations(group, count) for group, count in zip(strata, quota))):
        indices = tuple(i for group in arr for i in group)
        row_mass = sum(columns[i] for i in indices)
        gain = dual_gain(gram, cross, indices, lam)
        assert 0 <= row_mass / (lam + high) <= gain <= row_mass / (lam + ell) <= upper
        assert gain <= full
        best = gain if best is None else max(best, gain)
        checked += 1
    top_gain = dual_gain(gram, cross, top, lam)
    assert mass / (lam + high) <= top_gain <= best <= min(full, upper)
    return checked, columns, top, top_gain, best, full, upper


def generated():
    rng = Random(561091)
    totals = {"cases": 0, "feasible_rosters": 0, "tight_quota": 0, "tight_full": 0,
              "top_energy_strictly_suboptimal": 0, "full_tighter_than_quota": 0,
              "quota_tighter_than_full": 0, "zero_cardinality": 0}
    for trial in range(96):
        n = trial % 8 + 1
        dim = trial % 3 + 2
        floor = Q(trial % 3, 2)
        # An independent candidate-specific coordinate offset ensures K >= floor**2 I.
        base = [tuple(Q(rng.randrange(-4, 5), 4) for _ in range(dim)) for _ in range(n)]
        features = [row + tuple(floor if i == j else Q(0) for j in range(n))
                    for i, row in enumerate(base)]
        # Scale four target rows by 1/2 to make their trace the exact unweighted mean.
        targets = [tuple(Q(rng.randrange(-5, 6), 10) for _ in range(dim)) + (Q(0),) * n
                   for _ in range(4)]
        cross = [[dot(t, f) for f in features] for t in targets]
        gram = shifted_gram(features, Q(0))
        ell, high = floor**2, floor**2 + sum(dot(f, f) for f in base)
        lam = Q(trial % 5 + 1, 8)
        strata = [tuple(i for i in range(n) if i % 3 == g) for g in range(3)]
        quotas = [len(group) if trial % 7 == 0 else rng.randrange(min(2, len(group)) + 1)
                  for group in strata]
        if trial % 13 == 0:
            quotas = [0] * len(strata)
        count, _, top, top_gain, best, full, upper = certificates(
            gram, cross, strata, quotas, lam, ell, high)
        assert top_gain == primal_gain(features, targets, top, lam)
        assert full == primal_gain(features, targets, tuple(range(n)), lam)
        totals["cases"] += 1
        totals["feasible_rosters"] += count
        totals["tight_quota"] += upper == best
        totals["tight_full"] += full == best
        totals["top_energy_strictly_suboptimal"] += top_gain < best
        totals["full_tighter_than_quota"] += full < upper
        totals["quota_tighter_than_full"] += upper < full
        totals["zero_cardinality"] += sum(quotas) == 0
    assert all(totals.values())
    return totals


def witnesses():
    diagonal = [[Q(1), Q(0)], [Q(0), Q(4)]]
    first = [[Q(1), Q(0)]]
    second = [[Q(0), Q(2)]]
    upper = dual_gain(diagonal, first, (0, 1), Q(1))
    lower = dual_gain(diagonal, second, (0, 1), Q(1))
    assert upper == Q(1, 2) and lower == Q(4, 5)

    k = 6
    lam = Q(1, 16)
    gram = [[Q(1)] * k for _ in range(k)]
    dup = dual_gain(gram, [[Q(1)] * k], tuple(range(k)), lam)
    separable_upper = k / lam
    assert dup == k / (lam + k) == Q(96, 97)
    assert separable_upper / dup == 97

    # Fixed quotas require one row from {0, 2} and one row from {1}.
    # Columns 0/1 are duplicates, each with higher individual energy than column 2.
    gram = [[Q(1), Q(1), Q(0)], [Q(1), Q(1), Q(0)], [Q(0), Q(0), Q(1)]]
    cross = [[Q(1), Q(1), Q(3, 4)]]
    _, _, top, gtop, gbest, full, bound = certificates(
        gram, cross, [(0, 2), (1,)], [1, 1], Q(1), Q(0), Q(2))
    assert top == (0, 1)
    assert gtop == Q(2, 3) < gbest == Q(25, 32) < full == Q(91, 96) < bound == 2
    # The stricter full-pool ceiling proves this same-moment threshold infeasible.
    target = Q(3, 10)
    assert gbest - gtop < full - gtop < target <= bound - gtop
    return {
        "diagonal_upper_equality": str(upper),
        "diagonal_lower_equality": str(lower),
        "identical_gain": str(dup),
        "identical_separable_upper": str(separable_upper),
        "identical_upper_over_exact": str(separable_upper / dup),
        "diversity_example": {"largest_energy_gain": str(gtop), "best_quota_gain": str(gbest),
                              "full_pool_gain": str(full), "quota_ceiling": str(bound),
                              "same_moment_gain_threshold_ruled_out_by_full_pool": str(target)},
    }


if __name__ == "__main__":
    print(json.dumps({"study": "e561-ridge-quota-certificate", "arithmetic": "exact rational",
                      "generated": generated(), "witnesses": witnesses()},
                     sort_keys=True, indent=2))
