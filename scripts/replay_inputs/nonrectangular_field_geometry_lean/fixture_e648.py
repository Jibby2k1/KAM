"""Exact generated support, curvature, and mode checks."""

from fractions import Fraction
from itertools import product
import json

F = Fraction


def exact_masses(rows, cols, support, a, b):
    cells = {(i, j): F(a[i] * b[j]) for i, j in support}
    total = sum(cells.values())
    row_mass = {i: sum(w for (r, _), w in cells.items() if r == i) for i in rows}
    col_mass = {j: sum(w for (_, c), w in cells.items() if c == j) for j in cols}
    return cells, total, row_mass, col_mass


def check_finite_support():
    rows = cols = range(3)
    universe = tuple(product(rows, cols))
    panels = [
        ((1, 1, 1), (1, 1, 1)),
        ((8, 2, 1), (1, 3, 7)),
        ((2, 11, 5), (3, 1, 8)),
        ((9, 1, 4), (11, 2, 1)),
        ((F(1, 100), 2, 3), (F(1, 14), F(7, 3), F(5, 2))),
    ]
    observations = {"nonempty_3x3_supports": 0, "rectangular_supports": 0,
                    "probability_and_curvature_checks": 0, "negative_hole_checks": 0,
                    "field_argmax_checks_with_cell_present": 0}
    for mask in range(1, 1 << len(universe)):
        support = {cell for bit, cell in enumerate(universe) if mask & (1 << bit)}
        R = {r for r, _ in support}
        C = {c for _, c in support}
        rectangular = support == set(product(R, C))
        observations["nonempty_3x3_supports"] += 1
        observations["rectangular_supports"] += int(rectangular)
        for a, b in panels:
            masses, Z, rMass, cMass = exact_masses(rows, cols, support, a, b)
            joint = {cell: masses.get(cell, F(0)) / Z for cell in universe}
            row_p = {r: rMass[r] / Z for r in rows}
            col_p = {c: cMass[c] / Z for c in cols}
            assert sum(joint.values()) == sum(row_p.values()) == sum(col_p.values()) == 1
            assert {cell for cell, value in joint.items() if value > 0} == support
            product_form = all(joint[i, j] == row_p[i] * col_p[j] for i, j in universe)
            assert product_form == rectangular
            for i, j in universe:
                # Log-partition derivative by independent bivariate mass coefficients.
                # Variables multiply row and column weights by 1+x and 1+y.
                # First derivatives of exp at zero make the mixed derivative the same
                # at the original unit tilts. The 2x2 mixed coefficient is computed
                # independently by evaluating the total at four multiplier states.
                def partition_at(row_multiplier, col_multiplier):
                    return sum(w * (row_multiplier if r == i else 1)
                               * (col_multiplier if c == j else 1)
                               for (r, c), w in masses.items())

                z00 = partition_at(1, 1)
                z10 = partition_at(2, 1)
                z01 = partition_at(1, 2)
                z11 = partition_at(2, 2)
                numerator = (z11 - z10 - z01 + z00) * z00 - (z10 - z00) * (z01 - z00)
                cross_derivative = numerator / z00**2
                centered = sum(p * (int(r == i) - row_p[i]) * (int(c == j) - col_p[j])
                               for (r, c), p in joint.items())
                assert cross_derivative == centered == joint[i, j] - row_p[i] * col_p[j]
                observations["probability_and_curvature_checks"] += 1
                if i in R and j in C and (i, j) not in support:
                    assert cross_derivative == -(row_p[i] * col_p[j]) < 0
                    observations["negative_hole_checks"] += 1

            row_modes = [i for i in R if a[i] == max(a[t] for t in R)]
            col_modes = [j for j in C if b[j] == max(b[t] for t in C)]
            for i, j in product(row_modes, col_modes):
                if (i, j) in support:
                    assert masses[i, j] == max(masses.values())
                    observations["field_argmax_checks_with_cell_present"] += 1
    return observations


def check_argmax_examples():
    cells, Z, r, c = exact_masses(range(2), range(3), {(0, 1), (0, 2), (1, 0)},
                                (2, 1), (3, 1, 1))
    assert r[0] > r[1] and c[0] > max(c[1], c[2]) and (0, 0) not in cells
    assert cells[1, 0] == 3 and Z == 7

    cells, Z, r, c = exact_masses(range(2), range(2), {(0, 0), (0, 1), (1, 0)}, (3, 2), (2, 3))
    assert r[0] > r[1] and c[0] > c[1] and cells[0, 0] < cells[0, 1]
    assert Z == 19 and cells[0, 0] == 6 and cells[0, 1] == 9
    return {"marginal_modes_missing_exact": True, "marginal_modes_inferior_exact": True}


if __name__ == "__main__":
    print(json.dumps({"generated_only": True, **check_finite_support(),
                      **check_argmax_examples()}, sort_keys=True, separators=(",", ":")))
