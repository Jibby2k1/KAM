"""Independent finite checks of the mask laws and the two sharp witnesses."""

from fractions import Fraction
from itertools import compress, product
import json


def masks(rows):
    return [tuple(compress(range(rows), bits)) for bits in product((0, 1), repeat=rows)]


def restrict(rows, kept):
    return tuple(rows[i] for i in kept)


def finite_factorizations():
    domain = list(product((0, 1), repeat=2))
    objectives = list(product((0, 1), repeat=len(domain)))
    tested = factorable = 0
    for kept in masks(2):
        observed = [restrict(rows, kept) for rows in domain]
        fibers = sorted(set(observed))
        induced = set()
        # Enumerate every table on the masked domain.
        for table in product((0, 1), repeat=len(fibers)):
            reader = dict(zip(fibers, table))
            induced.add(tuple(reader[entry] for entry in observed))
        for table in objectives:
            independent = all(table[i] == table[j] or observed[i] != observed[j]
                              for i, j in product(range(len(domain)), repeat=2))
            assert (table in induced) == independent
            tested += 1
            factorable += independent
    return {"mask_objective_pairs": tested, "factorable_pairs": factorable}


def local_map(i, row):
    a, b = row
    return a**2 + (i + 1) * b, a - b


def loss(mapped):
    # Coupling among the registered outputs is allowed.
    return sum((i + 1) * entry[1] for i, entry in enumerate(mapped)) + sum(x[0] for x in mapped)**2


def rowwise_objective(rows, kept):
    return loss(restrict(tuple(local_map(i, row) for i, row in enumerate(rows)), kept))


def changed_coordinate(rows, i, j, delta):
    return tuple(tuple(c + delta if (r, k) == (i, j) else c for k, c in enumerate(row))
                 for r, row in enumerate(rows))


def numeric_masks():
    domain = tuple(product(tuple(product((-1, 0, 1), repeat=2)), repeat=3))
    perturbations = (Fraction(-2), Fraction(-1, 2), Fraction(0), Fraction(3, 2))
    comparisons = coordinate_checks = line_checks = 0
    for kept in masks(3):
        omitted = set(range(3)) - set(kept)
        same_rows = {}
        for rows in domain:
            observed = restrict(rows, kept)
            direct = rowwise_objective(rows, kept)
            selected_first = loss(tuple(local_map(i, row) for i, row in zip(kept, observed)))
            assert direct == selected_first
            assert direct == same_rows.setdefault(observed, direct)
            comparisons += 1
            for step in perturbations:
                for i, j in product(sorted(omitted), range(2)):
                    assert rowwise_objective(changed_coordinate(rows, i, j, step), kept) == direct
                    coordinate_checks += 1
                altered = tuple((a + (i + 1) * step, b - (i + 2) * step) if i in omitted else (a, b)
                                for i, (a, b) in enumerate(rows))
                assert rowwise_objective(altered, kept) == direct
                line_checks += 1
    return {"states": len(domain), "masks": len(masks(3)), "mask_state_comparisons": comparisons,
            "single_coordinate_tests": coordinate_checks, "simultaneous_direction_tests": line_checks}


def terminal_mask():
    kept = (2, 5)
    table = {}
    checked = 0
    for rows in product((0, 1), repeat=6):
        x = tuple((row, 2 * row - 1) for row in rows)
        terminal_values = (rows[2], rows[5])
        objective = rowwise_objective(x, kept)
        assert objective == table.setdefault(terminal_values, objective)
        checked += 1
    return {"batch_size": 2, "positions_per_sequence": 3, "states": checked, "terminal_fibers": len(table)}


def boundary_witnesses():
    steps = list(map(Fraction, ("-2", "-1/2", "0", "1", "3/2")))
    paths = [(step, Fraction(0)) for step in steps]
    assert all(restrict(x, (1,)) == (0,) for x in paths)
    cross_mixed_later = [restrict((x[0], x[1] + x[0]), (1,))[0] for x in paths]
    identity_then_aux = [restrict(x, (1,))[0] + x[0] for x in paths]
    for output in (cross_mixed_later, identity_then_aux):
        assert output == steps and output[3] != output[2]
        assert all((y2 - y1) / (t2 - t1) == 1
                   for (t1, y1), (t2, y2) in zip(zip(steps, output), zip(steps[1:], output[1:])))
    return {"rows": 2, "masked_paths": len(paths), "witnesses": 2, "exact_secant_slopes": 2 * (len(paths) - 1)}


if __name__ == "__main__":
    print(json.dumps({"finite_mask_factorizations": finite_factorizations(), "nonlinear_rowwise_cases": numeric_masks(),
                      "batched_terminal_mask": terminal_mask(), "counterexamples": boundary_witnesses()},
                     indent=2, sort_keys=True))
