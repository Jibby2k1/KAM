"""Check the linear-cost formulas against exact dense matrix multiplication."""

import json
from fractions import Fraction
from random import Random


def matmul(left, right):
    return tuple(tuple(sum(a * b for a, b in zip(row, col, strict=True))
                       for col in zip(*right, strict=True))
                 for row in left)


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def matvec(matrix, vector):
    return tuple(dot(row, vector) for row in matrix)


def diagonal(values):
    return tuple(tuple(v if i == j else 0 for j in range(len(values)))
                 for i, v in enumerate(values))


def centered_map(mu):
    return (*diagonal((1,) * len(mu) + (0,))[:-1], (*mu, 1))


def check_case(mu, rates, gradient):
    inverse = centered_map(tuple(-m for m in mu))
    forward = centered_map(mu)
    base = diagonal(rates)
    centered_gradient = matvec(transpose(inverse), gradient)
    full_step = matvec(base, gradient)
    true_centered = matmul(matmul(forward, base), transpose(forward))
    dense_step = matvec(true_centered, centered_gradient)
    fast_slope = tuple(d * (u + m * centered_gradient[-1])
                       for d, u, m in zip(rates[:-1], centered_gradient[:-1], mu, strict=True))
    fast_bias = rates[-1] * centered_gradient[-1] + dot(mu, fast_slope)
    assert dense_step == (*fast_slope, fast_bias)
    assert matvec(inverse, dense_step) == full_step
    effective_quadratic = sum(d * g**2 for d, g in zip(rates, gradient, strict=True))
    assert effective_quadratic == dot(centered_gradient, dense_step)
    if min(rates) >= 0:
        assert effective_quadratic >= 0
    diagonal_only = diagonal(tuple(row[i] for i, row in enumerate(true_centered)))
    diagonal_decoded = matvec(inverse, matvec(diagonal_only, centered_gradient))
    if gradient[-1] == 0:
        assert diagonal_decoded[:-1] == full_step[:-1]
        assert diagonal_decoded[-1] == -dot(mu, full_step[:-1])
    return diagonal_decoded != full_step


def main():
    rng = Random(410067)
    checked = diagonal_changes = zero_bias_grad_cases = nonnegative_cases = 0

    def draw():
        return Fraction(rng.randrange(-6, 7), rng.randrange(1, 6))

    for width in (0, 1, 2, 4, 8):
        for index in range(129):
            center = tuple(draw() for _ in range(width))
            rates = tuple(draw() for _ in range(width + 1))
            gradient = tuple(draw() for _ in range(width + 1))
            if index % 2 == 0:
                rates = tuple(map(abs, rates))
            if index % 3 == 0:
                gradient = (*gradient[:-1], Fraction(0))
            diagonal_changes += check_case(center, rates, gradient)
            zero_bias_grad_cases += gradient[-1] == 0
            nonnegative_cases += min(rates) >= 0
            checked += 1
    assert check_case((2,), (3, 1), (1, 0))
    print(json.dumps({"exact_dense_matrix_replays": checked,
                      "nonnegative_quadratic_cases": nonnegative_cases,
                      "zero_effective_bias_gradient_cases": zero_bias_grad_cases,
                      "diagonal_omission_changed_cases": diagonal_changes,
                      "witness": {"physical_step": [3, 0], "diagonal_only_decoded_step": [3, -6]}},
                     sort_keys=True))


if __name__ == "__main__":
    main()
