"""Independent generated rational checks for the E634 null-space certificate."""

from fractions import Fraction as F
from itertools import combinations, product
import json


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def matmul(a, b):
    columns = transpose(b)
    return tuple(tuple(dot(row, col) for col in columns) for row in a)


def row_sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def outer(a, b):
    return tuple(tuple(x*y for y in b) for x in a)


def basis(n):
    return tuple(tuple(F(i == j) for j in range(n)) for i in range(n))


def matrix_rank(rows):
    values = [list(map(F, r)) for r in rows]
    pivot = 0
    for column in range(len(values[0]) if values else 0):
        present = next((i for i in range(pivot, len(values)) if values[i][column]), None)
        if present is None:
            continue
        values[pivot], values[present] = values[present], values[pivot]
        factor = values[pivot][column]
        values[pivot] = [x/factor for x in values[pivot]]
        for i in range(len(values)):
            if i == pivot or not values[i][column]:
                continue
            scale = values[i][column]
            values[i] = [x-scale*y for x, y in zip(values[i], values[pivot], strict=True)]
        pivot += 1
    return pivot


def score(q, w, key):
    return dot(q, tuple(dot(row, key) for row in w))


def contrast_rows(banks, *, left=None):
    for q, keys in banks:
        if left is not None:
            q = tuple(dot(q, col) for col in transpose(left))
        for key in keys[1:]:
            yield tuple(x for row in outer(q, row_sub(key, keys[0])) for x in row)


def product_energy(banks, w):
    queries = tuple(q for q, _ in banks)
    differences = tuple(row_sub(k, bank[0]) for _, bank in banks for k in bank[1:])
    assert matrix_rank(queries) == len(w) and matrix_rank(differences) == len(w[0])
    return sum(score(q, w, diff)**2 for q, diff in product(queries, differences)) / F(len(queries)*len(differences))


def main_witness():
    e0, e1, e2 = basis(3)
    origin = (F(0),)*3
    over_e2 = (F(1), F(0), F(1))
    banks = (
        (e0, (origin, e0, e1, e2)),
        (e1, (origin, e0, e1, e2)),
        (e2, (e2, over_e2)),
        (over_e2, (e2, (F(0), F(1), F(1)))),
    )
    omit = tuple(sorted(range(len(banks)), key=lambda i: (-len(banks[i][1]), i))[:2])
    keep = tuple(b for i, b in enumerate(banks) if i not in omit)
    equation_count = sum(len(keys)-1 for _, keys in keep)
    assert equation_count == min(sum(len(banks[i][1])-1 for i in survivor)
                                for survivor in combinations(range(4), 2)) == 2
    left = transpose((e2,))
    coefficients = (e2,)
    assert matrix_rank(left) == 1 and equation_count < 1*3
    assert matmul(tuple(banks[i][0] for i in omit), left) == ((0,), (0,))
    w = matmul(left, coefficients)
    assert matrix_rank(w) == 1
    assert matrix_rank(tuple(contrast_rows(keep, left=left))) == equation_count
    assert matrix_rank(tuple(contrast_rows(banks))) == 8
    checked = 0
    constant_shifts = []
    for idx, (q, bank) in enumerate(banks):
        shift = tuple(score(q, w, key) for key in bank)
        constant_shifts.append(shift[0])
        assert len(set(shift)) == 1 and (idx not in omit or shift[0] == 0)
        # Exact positive weights equivalent to scores in log-2 units.
        stock = tuple(F(i % 3 - 1) for i in range(len(bank)))
        raw = tuple(stock[i] + shift[i] for i in range(len(bank)))
        normalizer = sum(F(2)**int(s) for s in stock)
        new_normalizer = sum(F(2)**int(s) for s in raw)
        for i, j in product(range(len(bank)), repeat=2):
            assert raw[i]-raw[j] == stock[i]-stock[j]
            assert F(2)**int(raw[i])/new_normalizer == F(2)**int(stock[i])/normalizer
            checked += 1
    e_prod = product_energy(banks, w)
    assert e_prod == F(1,8) and constant_shifts == [0, 0, 1, 1]
    return {'p': 3, 'd': 3, 'width_certificate': 1, 'paired_score_differences_checked': checked,
            'unrestricted_equation_rank': 8, 'fixed_left_nullity': 1,
            'nonzero_constant_shift_endpoints': sum(x != 0 for x in constant_shifts),
            'unweighted_joint_score_change_energy': '0', 'uniform_product_energy': str(e_prod)}


def boundary_witnesses():
    e0, e1 = basis(2)
    z = (F(0), F(0))
    complete = ((e0, (z, e0, e1)), (e1, (z, e0, e1)))
    degenerate = ((e0, (z, e0, e1)), (e1, (z, e0, (F(2), F(0)))))
    left = transpose((e1,))
    independent = matrix_rank(tuple(contrast_rows(complete[1:], left=left)))
    dependent = matrix_rank(tuple(contrast_rows(degenerate[1:], left=left)))
    assert len(complete[1][1])-1 == len(degenerate[1][1])-1 == 2
    assert independent == 2 and dependent == 1
    assert matrix_rank(tuple(contrast_rows(complete))) == 4
    w = matmul(left, (e1,))
    assert all(score(q, w, k) == 0 for q, keys in degenerate for k in keys)
    assert product_energy(degenerate, w) == F(1,8)
    return {'equation_count_equals_parameter_count': True, 'full_equation_kernel_dimension': 0,
            'dependent_equation_kernel_dimension': 1, 'dependent_nonzero_witness_product_energy': '1/8'}


if __name__ == '__main__':
    print(json.dumps({'generated_only': True, 'strict_count_witness': main_witness(),
                      'equal_count_boundary_examples': boundary_witnesses()}, sort_keys=True, separators=(',', ':')))
