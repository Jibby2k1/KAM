"""Independent exact checks for the ragged-bank coordinate stationarity laws."""

from fractions import Fraction as F
from itertools import product
import json

ALIASES = (0, 1)
SLOTS = tuple(product(ALIASES, repeat=2))
COORDINATES = SLOTS


def cell_score(matrix, query, cell):
    return sum(matrix[q, k] for q, k in zip(query, cell))


def count_coordinate(query, cell, coordinate):
    return tuple(zip(query, cell)).count(coordinate)


def negative_gradient(examples, matrix, units_per_log_two):
    result = dict.fromkeys(COORDINATES, F(0))
    for query, bank in examples:
        gold = cell_score(matrix, query, query)
        powers = {cell: F(cell_score(matrix, query, cell) - gold, units_per_log_two) for cell in bank}
        assert all(exponent.denominator == 1 for exponent in powers.values())
        unscaled = {cell: F(2) ** exponent.numerator for cell, exponent in powers.items()}
        total = sum(unscaled.values())
        for coord in COORDINATES:
            correction = sum(weight * count_coordinate(query, cell, coord)
                             for cell, weight in unscaled.items()) / total
            result[coord] += count_coordinate(query, query, coord) - correction
    return result


def interpolated_negative_gradient_one(query, bank, matrix, coord):
    """Recover the polynomial's slope from three evaluations, with no count input."""
    def partition_at(z):
        total = F(0)
        for cell in bank:
            first = F(2) ** matrix[query[0], cell[0]]
            if (query[0], cell[0]) == coord:
                first *= z
            second = F(2) ** matrix[query[1], cell[1]]
            if (query[1], cell[1]) == coord:
                second *= z
            total += first * second
        return total

    z1, z2, z3 = (partition_at(F(j)) for j in (1, 2, 3))
    quadratic = (z3 - 2 * z2 + z1) / 2
    slope_at_one = z2 - z1 - quadratic
    translated = {key: val + int(key == coord) for key, val in matrix.items()}
    gold_slope = cell_score(translated, query, query) - cell_score(matrix, query, query)
    return gold_slope - slope_at_one / z1


def all_cases():
    return [(query, tuple(slot for bit, slot in enumerate(SLOTS) if mask & (1 << bit)))
            for query in SLOTS for mask in range(1, 1 << len(SLOTS))
            if mask & (1 << SLOTS.index(query))]


def finite_enumeration():
    cases = all_cases()
    base = dict(zip(COORDINATES, (2, -1, 1, 0)))
    gradient_checks, held_checks, rescue_checks, stationary_shape_checks = 0, 0, 0, 0
    graded = []
    for q, bank in cases:
        direct = negative_gradient(((q, bank),), base, 1)
        for coord in COORDINATES:
            assert direct[coord] == interpolated_negative_gradient_one(q, bank, base, coord)
            gradient_checks += 1
        graded.append(direct)
    for l, r in product(range(len(cases)), repeat=2):
        examples = (cases[l], cases[r])
        exact = {coord: graded[l][coord] + graded[r][coord] for coord in COORDINATES}
        active = {alias for q, bank in examples for cell in bank for alias, key in zip(q, cell)
                  if alias != key}
        used_cross = {coord for q, bank in examples for cell in bank for coord in zip(q, cell)
                      if coord[0] != coord[1]}
        for i, j in COORDINATES:
            if i == j:
                assert exact[i, j] >= 0 and (exact[i, j] > 0) == (i in active)
            else:
                assert exact[i, j] <= 0 and (exact[i, j] < 0) == ((i, j) in used_cross)
            stationary_shape_checks += 1
        representative = {coord: F((value > 0) - (value < 0)) for coord, value in exact.items()}
        for q, bank in cases:
            distinct_scores = all(cell_score(representative, q, q) >
                                  cell_score(representative, q, k) for k in bank if k != q)
            separated = all(any(a in active and a != b for a, b in zip(q, k))
                            for k in bank if k != q)
            assert distinct_scores == separated
            if separated and active != set(ALIASES) and len(bank) > 1:
                rescue_checks += 1
            held_checks += 1
    return {"nonempty_two_by_two_case_banks_containing_the_target": len(cases),
            "exact_interpolated_coordinate_derivatives": gradient_checks,
            "signed_stationarity_coordinate_readouts": stationary_shape_checks,
            "all_ragged_bank_criterion_checks": held_checks,
            "strict_retrieval_with_an_inactive_identity": rescue_checks}


def exact_stationary_examples():
    q = (0, 1)
    quiet = ((q, (q, (0, 0))),)
    expanded = quiet + ((q, (q, (1, 1))),)
    before = dict(zip(COORDINATES, (0, 0, -1, 1)))
    after = dict(zip(COORDINATES, (1, -1, -1, 1)))
    # Units are (log 2)/2 for this pair. The effective coefficient times the unit is 1/3.
    for examples, matrix in ((quiet, before), (expanded, after)):
        assert negative_gradient(examples, matrix, 2) == {coord: F(value, 3)
                                                          for coord, value in matrix.items()}
    ragged = (q, (0, 0), (1, 1))
    assert (1, 0) not in ragged
    assert cell_score(before, q, (1, 1)) == cell_score(before, q, q)
    assert cell_score(before, q, (0, 0)) < cell_score(before, q, q)
    assert all(cell_score(after, q, k) < cell_score(after, q, q) for k in ragged if k != q)

    ragged_train = ((q, ragged),)
    assert negative_gradient(ragged_train, after, 2) == {coord: F(value, 4)
                                                         for coord, value in after.items()}
    ragged_probabilities = {q: F(1, 2), (0, 0): F(1, 4), (1, 1): F(1, 4)}
    row_mass = sum(p for (i, _), p in ragged_probabilities.items() if i == q[0])
    col_mass = sum(p for (_, j), p in ragged_probabilities.items() if j == q[1])
    assert ragged_probabilities[q] - row_mass * col_mass == F(-1, 16)

    repeated = (((0, 0), ((0, 0), (1, 1))),)
    doubled_matrix = dict(zip(COORDINATES, (1, -1, 0, 0)))
    # Two occurrences of the same coordinate give multiplicity 2.
    assert negative_gradient(repeated, doubled_matrix, 4) == {
        coord: F(2 * value, 3) for coord, value in doubled_matrix.items()}
    return {"exact_positive_ridge_witnesses": 4, "repeated_alias_multiplicity_two_checked": True,
            "same_ridge_activation_transition_and_hole_transfer": True,
            "ragged_training_stationarity_with_mixed_covariance": "-1/16"}


if __name__ == "__main__":
    print(json.dumps({"generated_only": True, "fit_performed": False,
                      **finite_enumeration(), **exact_stationary_examples()},
                     sort_keys=True, separators=(",", ":")))
