#!/usr/bin/env python3
"""Independent exact arithmetic fixtures for the rectangular score-energy certificate."""
from fractions import Fraction as F
import json


def dot(x, y):
    assert len(x) == len(y)
    return sum((a * b for a, b in zip(x, y)), F(0))


def transpose(matrix):
    assert len({len(row) for row in matrix}) == 1
    return list(zip(*matrix))


def apply(matrix, vector):
    return tuple(dot(row, vector) for row in matrix)


def raw_score(vector, update, direction):
    return dot(vector, apply(update, direction))


def energy(left, update, right):
    return sum((raw_score(q, update, d) ** 2 for q in left for d in right), F(0))


def outer(left, right, scale=F(1)):
    return tuple(tuple(scale * a * b for b in right) for a in left)


def all_minors_zero(matrix):
    rows, columns = len(matrix), len(matrix[0])
    return all(
        matrix[i][k] * matrix[j][l] == matrix[i][l] * matrix[j][k]
        for i in range(rows)
        for j in range(i + 1, rows)
        for k in range(columns)
        for l in range(k + 1, columns)
    )


def main():
    left = ((3, 0), (4, 0))
    right = ((0, 5, 0),)
    raw_q, raw_d = (25, 0), (0, 5, 0)
    dual_u, dual_v = (3, 4), (1,)
    x, y = (1, 0), (0, F(1, 5), 0)
    assert apply(transpose(left), dual_u) == raw_q
    assert apply(transpose(right), dual_v) == raw_d
    assert apply(left, x) == dual_u and apply(right, y) == dual_v
    # The complete left lift family is u + s*(4,-3). The complete right lift is v alone.
    direction = (4, -3)
    assert apply(transpose(left), direction) == (0, 0)
    assert dot(dual_u, direction) == 0
    for step in map(F, ('-11/5', '-1', '0', '1/3', '2')):
        lift = tuple(z + step * w for z, w in zip(dual_u, direction))
        assert apply(transpose(left), lift) == raw_q
        assert dot(lift, lift) == 25 + 25 * step**2
    dual_product_squared = dot(dual_u, dual_u) * dot(dual_v, dual_v)
    cap = F(2)
    covered = []
    for target in map(F, ('-10', '-7/3', '0', '1/2', '10')):
        witness = outer(x, y, target / dual_product_squared)
        observed = energy(left, witness, right)
        assert observed == target**2 / dual_product_squared <= cap**2
        assert raw_score(raw_q, witness, raw_d) == target
        assert all_minors_zero(witness)
        covered.append({'energy_squared': str(observed), 'margin': str(target)})
    assert covered[0]['energy_squared'] == covered[-1]['energy_squared'] == '4'

    missing_q, missing_d = (0, 1), (0, 0, 1)
    null_x, null_y = missing_q, missing_d
    assert apply(left, null_x) == (0, 0) and apply(right, null_y) == (0,)
    # Row combinations always have zero on the raw coordinate of the respective missing factor.
    assert all(row[-1] == 0 for row in left + right)
    null = []
    for target in map(F, ('-1000', '0', '1000', '9/7')):
        null_left = outer(null_x, raw_d, target / dot(raw_d, raw_d))
        null_right = outer(raw_q, null_y, target / dot(raw_q, raw_q))
        null_both = outer(null_x, null_y, target)
        for witness in (null_left, null_right, null_both):
            assert energy(left, witness, right) == 0 and all_minors_zero(witness)
        assert raw_score(missing_q, null_left, raw_d) == target
        assert raw_score(raw_q, null_right, missing_d) == target
        assert raw_score(missing_q, null_both, missing_d) == target
        assert raw_score((0, 0), null_left, raw_d) == 0
        assert raw_score(raw_q, null_right, (0, 0, 0)) == 0
        null.append(str(target))

    # Identical marginals with independent draws versus paired draws.
    bank = ((1, 0), (0, 1))
    weight_roots = (F(3, 5), F(4, 5))
    probabilities = tuple(value**2 for value in weight_roots)
    assert sum(probabilities) == 1
    weighted = tuple(tuple(weight * a for a in row) for weight, row in zip(weight_roots, bank))
    update = outer(bank[0], bank[1])
    product = energy(weighted, update, weighted)
    direct = sum(probabilities[i] * probabilities[j] * raw_score(q, update, d)**2
                 for i, q in enumerate(bank) for j, d in enumerate(bank))
    joint = sum(p * raw_score(q, update, q)**2 for p, q in zip(probabilities, bank))
    assert product == direct == F(144, 625) and joint == 0

    print(json.dumps({
        'covered_dual_product_squared': str(dual_product_squared),
        'covered_rank_at_most_one': covered,
        'row_span_obstruction_zero_energy_each_side_and_both': null,
        'same_marginal_product_energy_squared': str(product),
        'same_marginal_joint_energy_squared': str(joint),
        'zero_raw_factor_margin': '0',
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
