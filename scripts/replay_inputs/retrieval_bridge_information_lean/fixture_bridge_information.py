"""Independent rational inversion and determinant checks for bridge information."""
from fractions import Fraction as F
from itertools import product
import json
from random import Random


def identity(n):
    return tuple(tuple(F(i == j) for j in range(n)) for i in range(n))


def updated(A, w, x):
    return tuple(tuple(A[i][j] + w * x[i] * x[j] for j in range(len(x)))
                 for i in range(len(x)))


def inverse_det(A):
    n = len(A)
    work = [list(row) + list(prior) for row, prior in zip(A, identity(n))]
    det = F(1)
    for j in range(n):
        pivot = next(i for i in range(j, n) if work[i][j])
        if pivot != j:
            work[j], work[pivot] = work[pivot], work[j]
            det = -det
        factor = work[j][j]
        det *= factor
        work[j] = [value / factor for value in work[j]]
        for i in range(n):
            if i != j:
                coefficient = work[i][j]
                work[i] = [a - coefficient*b for a, b in zip(work[i], work[j])]
    assert tuple(tuple(row[:n]) for row in work) == identity(n)
    return tuple(tuple(row[n:]) for row in work), det


def bilinear(z, A, x):
    return sum(z[i] * A[i][j] * x[j] for i, j in product(range(len(A)), repeat=2))


def check_update(A, z, x, y, weight):
    B, det = inverse_det(A)
    A_next = updated(A, weight, x)
    B_next, det_next = inverse_det(A_next)
    denominator = 1 + weight * bilinear(x, B, x)
    before, after = bilinear(z, B, z), bilinear(z, B_next, z)
    cross = bilinear(z, B, x)
    assert det > 0 and denominator >= 1 and det_next == det * denominator
    assert before - after == weight * cross**2 / denominator
    assert before >= after >= 0
    if weight > 0:
        assert (before == after) == (cross == 0)
    assert bilinear(z, B_next, y) == (bilinear(z, B, y)
                                   - weight * cross * bilinear(y, B, x) / denominator)
    return A_next, B, B_next, denominator, before-after


def main():
    rng = Random(421097)
    cases = 0
    marginal_returns_cases = 0
    for n in (2, 3, 4, 5):
        for _ in range(48):
            A = identity(n)
            for _ in range(3):
                A = updated(A, F(rng.randint(1, 4), rng.randint(1, 6)),
                            tuple(rng.randint(-3, 3) for _ in range(n)))
            z, x, y = (tuple(rng.randint(-4, 4) for _ in range(n)) for _ in range(3))
            weight = F(rng.randint(0, 5), rng.randint(1, 5))
            A_next, B, B_next, _, _ = check_update(A, z, x, y, weight)
            later_weight = F(rng.randint(0, 5), rng.randint(1, 5))
            assert 1 + later_weight * bilinear(y, B_next, y) <= 1 + later_weight * bilinear(y, B, y)
            cases += 1
            marginal_returns_cases += 1

    A, z, x, preferred = identity(2), (0, 1), (2, 0), (0, 1)
    _, _, after_dopt, larger_factor, zero_benefit = check_update(A, z, x, preferred, F(1))
    _, _, after_target, smaller_factor, positive_benefit = check_update(A, z, preferred, x, F(1))
    assert larger_factor == 5 and smaller_factor == 2
    assert (bilinear(z, after_dopt, z), bilinear(z, after_target, z)) == (1, F(1, 2))
    assert zero_benefit == 0 and positive_benefit == F(1, 2)
    A_crossed = updated(A, F(1), (1, 1))
    _, _, _, _, increasing = check_update(A_crossed, z, (1, 0), preferred, F(1))
    assert increasing == F(1, 15)
    for direction in (1, -1):
        y = (0, direction)
        assert bilinear(z, after_target, y) == F(direction, 2)
    print(json.dumps({
        "finite_one_row_rational_matrices": cases,
        "dimensions": [2, 3, 4, 5],
        "diminishing_log_gain_comparisons": marginal_returns_cases,
        "d_opt_larger_det_factor": 5,
        "d_opt_preferred_target_variance": "1",
        "target_preferred_det_factor": 2,
        "target_preferred_target_variance": "1/2",
        "increased_target_reduction_after_preceding_row": "1/15",
        "same_precision_opposite_signed_predictions": ["1/2", "-1/2"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
