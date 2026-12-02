"""Independent exhaustive graph, mirrored-gradient and ridge fixtures."""

from fractions import Fraction as F
from itertools import product
import json

import numpy as np

import paired_e524 as work


def exhaustive_teacher_assignments():
    geometry = work.make_geometry(4)
    a = np.asarray([1, -1, 1, -1], dtype=np.int8)
    b = np.asarray([1, -1, -1, 1], dtype=np.int8)
    matrices = {
        graph: set() for graph in work.CONDITIONS
    }
    assignments = dict.fromkeys(work.CONDITIONS, 0)
    teacher = np.outer(a, b)
    for graph in work.CONDITIONS:
        edges = geometry.graph(graph)
        expected = tuple(teacher[i, j] for i, j in edges)
        for factors in product((-1, 1), repeat=8):
            x, y = factors[:4], factors[4:]
            matrix = tuple(u * v for u in x for v in y)
            if tuple(matrix[i * 4 + j] for i, j in edges) == expected:
                assignments[graph] += 1
                matrices[graph].add(matrix)
        oracle, _ = work.propagate(4, edges, expected)
        for i, j in product(range(4), repeat=2):
            surviving_signs = {model[4 * i + j] for model in matrices[graph]}
            assert surviving_signs == ({int(oracle[i, j])} if oracle[i, j] else {-1, 1})
    assert assignments == {"disconnected": 4, "connected": 2}
    assert {name: len(group) for name, group in matrices.items()} == {"disconnected": 2, "connected": 1}
    assert all({m[i * 4 + j] for m in matrices["disconnected"]} == {-1, 1} for i, j in geometry.held["cross"])
    return {"signed_factorizations": assignments, "unique_compatible_product_matrices": {k: len(v) for k, v in matrices.items()}}


def independent_observed_mirror_and_ridge():
    geom = work.make_geometry(4)
    basis = np.eye(geom.n, dtype=np.float64)
    teacher, flipped = work.teacher(524013, geom.n)
    summary = {}
    states = np.array([[.125, -.25, .3125, .5], [.25, .5, -.75, .125]], dtype=np.float64)
    for graph in work.CONDITIONS:
        edges = geom.graph(graph)
        i, j = work.rows(edges)
        true = work.labels(edges, *teacher)
        altered = work.labels(edges, *flipped)
        assert np.count_nonzero(true != altered) == (0 if graph == "disconnected" else 2)
        loss, grad = work.loss_gradient(states, i, j, true)
        weight = np.outer(*states)
        rows, signed_errors, independent = [], [], np.zeros_like(states)
        for (q, k), label in zip(edges, true, strict=True):
            exact_lift = np.outer(basis[q], basis[k])
            rows.append(exact_lift.ravel())
            for orientation in (-1, 1):
                candidate_plus, candidate_minus = orientation * basis[k] / 2, -orientation * basis[k] / 2
                pred = (basis[q] @ weight @ candidate_plus) - (basis[q] @ weight @ candidate_minus)
                residual = pred - orientation * label
                signed_errors.append(residual)
                independent[0][q] += residual * (states[1] @ (candidate_plus - candidate_minus))
                independent[1] += residual * states[0][q] * (candidate_plus - candidate_minus)
        rows = np.asarray(rows)
        assert np.linalg.matrix_rank(rows) == len(edges)
        assert np.all(np.sum(np.asarray(rows).reshape(-1, geom.n, geom.n), axis=(0, 2)) == 2)
        assert np.all(np.sum(np.asarray(rows).reshape(-1, geom.n, geom.n), axis=(0, 1)) == 2)
        count = len(signed_errors)
        verified_loss = sum(err ** 2 / 2 for err in signed_errors) / count
        verified_loss += work.RIDGE / (2 * geom.n) * np.square(states).sum()
        grad_error = np.abs((independent / count + work.RIDGE / geom.n * states) - grad).max()
        assert abs(loss - verified_loss) < 1e-15 and grad_error < 1e-15
        off_matrix = np.linalg.solve(rows.T @ rows + work.RIDGE * np.eye(geom.n ** 2), rows.T @ true)
        assert np.array_equal(off_matrix.reshape(geom.n, geom.n), work.linear_ridge(geom.n, edges, true))
        _, zero_gradient = work.loss_gradient(np.zeros_like(states), i, j, true)
        assert np.array_equal(zero_gradient, np.zeros_like(states))
        summary[graph] = {"max_mirrored_gradient_error": float(grad_error), "full_row_count_and_lift_rank": len(edges)}
    return summary


def exact_ridge_floor():
    ridge = F(1, 128)
    optimum = ridge - ridge**2 / 2
    assert optimum == F(255, 32768)
    for numerator in range(-128, 193):
        z = F(numerator, 64)
        value = (z - 1)**2 / 2 + ridge * abs(z)
        assert value >= optimum
        if z >= 0:
            assert value - optimum == (z - (1 - ridge))**2 / 2
    # The optimum may use an irrational square root per factor; its signed
    # products and squared magnitude sums are nevertheless exactly rational.
    product_magnitude = 1 - ridge
    n, m = 16, 32
    squared_magnitude_sum = 2 * n * product_magnitude
    direct = m * (product_magnitude - 1)**2 / (2 * m) + ridge * squared_magnitude_sum / (2 * n)
    assert direct == optimum
    return str(optimum)


def run():
    result = {
        "generated_only": True, "passed": True, "independent_rational_objective_optimum": exact_ridge_floor(),
        "exact_assignment_enumeration": exhaustive_teacher_assignments(),
        "explicit_mirror_rank_ridge_and_zero_init_replay": independent_observed_mirror_and_ridge(),
    }
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
