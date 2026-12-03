#!/usr/bin/env python3
"""Generated exact checks for finite write differences and trust-ball certificates."""

import json
from fractions import Fraction as F
from itertools import product
from random import Random


def squared_norm(vector):
    return sum(value * value for value in vector)


def dot(left, right):
    assert len(left) == len(right)
    return sum(x * y for x, y in zip(left, right))


def difference(left, right):
    assert len(left) == len(right)
    return tuple(x - y for x, y in zip(left, right))


def write(weights, values):
    return dot(weights, values) / sum(weights)


def uniform_expectation(values):
    return sum(values) / F(len(values))


def exact_write_fixture():
    first = (1, -1, 0, 0)
    second = (0, 0, 1, -1)
    values = (1, 0, 3, 2)
    baseline = uniform_expectation(values)
    centered_values = tuple(value - baseline for value in values)
    assert uniform_expectation(first) == uniform_expectation(second) == 0
    cross = dot(first, second) / F(len(first))
    assert cross == 0
    energy = squared_norm(first) / F(len(first))
    assert energy == squared_norm(second) / F(len(second)) == F(1, 2)
    tangent = dot(first, centered_values) / F(len(first))
    assert tangent == dot(second, centered_values) / F(len(second)) == F(1, 4)

    # t > 0 parameterizes exp(beta), so each weight t**coordinate is rational.
    tested = sorted({F(n, d) for n, d in product(range(1, 17), repeat=2)})
    strict = 0
    for t in tested:
        first_read = write(tuple(t**coordinate for coordinate in first), values)
        second_read = write(tuple(t**coordinate for coordinate in second), values)
        observed = second_read - first_read
        expected = 2 * (t + 1 / t - 2) / (2 + t + 1 / t)
        assert observed == expected
        assert observed == 2 * (t - 1)**2 / (t + 1)**2
        assert (observed > 0) == (t != 1)
        strict += observed > 0

    example = F(2)
    reads = tuple(write(tuple(example**c for c in direction), values) for direction in (first, second))
    assert reads == (F(14, 9), F(16, 9))
    return {
        "uniform_baseline_write": str(baseline),
        "rms_squared_each_direction": str(energy),
        "weighted_cross_inner_product": str(cross),
        "matched_write_tangent": str(tangent),
        "rational_exponential_parameters": len(tested),
        "strict_read_gaps": strict,
        "exp_beta_2_first_write": str(reads[0]),
        "exp_beta_2_second_write": str(reads[1]),
        "exp_beta_2_gap": str(reads[1] - reads[0]),
    }


def le_sum_of_square_roots(linear, first_square, second_square):
    """Decide linear <= sqrt(first_square) + sqrt(second_square) over rationals."""
    assert first_square >= 0 and second_square >= 0
    if linear <= 0:
        return True
    excess = linear**2 - first_square - second_square
    return excess <= 0 or excess**2 <= 4 * first_square * second_square


def witness_terms(operator, target, coefficient, direction):
    image = tuple(dot(row, coefficient) for row in operator)
    transposed = tuple(dot(column, direction) for column in zip(*operator))
    return dot(direction, target), squared_norm(transposed), squared_norm(difference(target, image))


def pythagorean_ball(ratio, scale, dimension):
    denominator = 1 + ratio**2
    x = scale * 2 * ratio / denominator
    y = scale * (1 - ratio**2) / denominator
    return (x, y) if dimension == 2 else (y, F(0), x)


def exact_trust_ball_fixture():
    rng = Random(738_019)
    operators = 128
    comparisons = 0
    positive_dual_comparisons = 0
    for _ in range(operators):
        operator = tuple(
            tuple(F(rng.randint(-8, 8), rng.randint(1, 5)) for _ in range(2))
            for _ in range(3)
        )
        target = tuple(F(rng.randint(-18, 18), rng.randint(1, 5)) for _ in range(3))
        for _ in range(8):
            direction = pythagorean_ball(F(rng.randint(-10, 10), rng.randint(1, 6)),
                                        F(rng.randint(1, 5), 5), 3)
            assert squared_norm(direction) <= 1
            candidate_squares = []
            for _ in range(8):
                coefficient = pythagorean_ball(F(rng.randint(-10, 10), rng.randint(1, 6)),
                                               F(rng.randint(1, 5), 5), 2)
                assert squared_norm(coefficient) <= 1
                linear, dual_square, residual_square = witness_terms(operator, target, coefficient, direction)
                assert le_sum_of_square_roots(linear, dual_square, residual_square)
                comparisons += 1
                positive_dual_comparisons += linear > 0 and linear**2 > dual_square
                candidate_squares.append(residual_square)
            # The best feasible candidate tested gives the tightest tested upper bound.
            assert le_sum_of_square_roots(linear, dual_square, min(candidate_squares))

    diagonal = ((2, 0), (0, 1))
    sharp = witness_terms(diagonal, (3, 0), (1, 0), (1, 0))
    assert sharp == (3, 4, 1)
    nonsharp = witness_terms(diagonal, (3, 4), (0, 1), (1, 0))
    assert nonsharp == (3, 4, 18)
    assert le_sum_of_square_roots(*nonsharp)

    # Removing either unit ball premise can invalidate the proposed lower bound.
    infeasible_primal = witness_terms(((1,),), (2,), (2,), (1,))
    infeasible_dual = witness_terms(((1,),), (2,), (1,), (2,))
    assert not le_sum_of_square_roots(*infeasible_primal)
    assert not le_sum_of_square_roots(*infeasible_dual)
    return {
        "rectangular_operators": operators,
        "feasible_primal_dual_comparisons": comparisons,
        "strictly_positive_dual_lower_comparisons": positive_dual_comparisons,
        "sharp_lower_and_upper": "1",
        "nonsharp_lower": "1",
        "nonsharp_feasible_residual_squared": "18",
        "infeasible_primal_counterexample": True,
        "infeasible_dual_counterexample": True,
    }


def main():
    print(json.dumps({
        "study": "kam-e738-tangent-match-trust-ball-lean-v1",
        "method": "generated-exact-rational",
        "finite_write": exact_write_fixture(),
        "trust_ball": exact_trust_ball_fixture(),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
