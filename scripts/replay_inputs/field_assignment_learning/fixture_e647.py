"""Independent invented two-alias checks without registered panel geometry."""
from dataclasses import replace
from itertools import product
import json

import numpy as np
from threadpoolctl import threadpool_limits

import run_e647 as runner


def batch():
    aliases = np.arange(33)
    key_names = np.arange(33, 66)
    queries, keys, target, rival, single = [], [], [], [], []
    for row, column in [((1, 0), (0, 1)), ((0, 1), (1, 0))]:
        bank = tuple(product(row, column))
        for a, b in [(0, 1), (1, 0)]:
            queries.append([a, b])
            keys.append([[r+33, c+33] for r, c in bank])
            target.append(bank.index((a, b)))
            rival.append(bank.index((b, a)))
            single.append([(r == a) != (c == b) for r, c in bank])
    result = runner.Batch(*map(np.asarray, (queries, keys, target, rival, single)))
    runner.audit_batch(result, aliases, key_names)
    try:
        runner.audit_batch(replace(result, target=np.roll(result.target, 1)), aliases, key_names)
    except ValueError:
        pass
    else:
        raise AssertionError("misregistered target accepted")
    return result


def verify():
    item = batch()
    x = np.array([1.3, -0.7, 0.5, 2.1])
    x_export = np.zeros((33, 33), dtype=np.float64)
    x_export[:2, :2] = x.reshape(2, 2)
    checks = {}
    for arm in runner.FITTED:
        design = runner.build_design(item, arm)
        value, gradient, hessian = runner.objective(x, design, derivatives=True)
        true_value, true_gradient = runner.independent_gradient(x_export, item, arm)
        assert abs(value - true_value) < 1e-14
        np.testing.assert_allclose(gradient, true_gradient[design.active], rtol=0, atol=1e-14)
        resolution = 1e-5
        probes = np.eye(4) * resolution
        candidate = [runner.objective(x + delta, design, derivatives=True) for delta in probes]
        opposite = [runner.objective(x - delta, design, derivatives=True) for delta in probes]
        gradient_fd = [(a[0]-b[0])/(2*resolution) for a,b in zip(candidate, opposite)]
        hessian_fd = np.stack([(a[1]-b[1])/(2*resolution) for a,b in zip(candidate, opposite)], axis=1)
        grad_error = float(np.max(np.abs(gradient-gradient_fd)))
        hessian_error = float(np.max(np.abs(hessian-hessian_fd)))
        assert grad_error <= 1e-9 and hessian_error <= 1e-9
        fitted, record = runner.fit_model(item, arm)
        assert record["active_coordinates"] == 4 and record["independent_gradient_norm"] < 1e-9
        checks[arm] = {"finite_difference_gradient_max_error": grad_error,
                       "finite_difference_hessian_max_error": hessian_error,
                       "newton_steps": record["steps"]}
        if arm == "symmetric":
            np.testing.assert_array_equal(fitted, np.zeros((33, 33), dtype=np.float64))
    symmetry = runner.direct_scores(x_export, item, "symmetric")
    np.testing.assert_array_equal(symmetry[::2].view(np.uint64), symmetry[1::2].view(np.uint64))
    np.testing.assert_array_equal(symmetry[np.arange(4), item.target],
                                  symmetry[np.arange(4), item.rival])
    position = np.broadcast_to(np.array([3.0, 2.0, 1.0, 0.0]), symmetry.shape)
    assert runner.metrics(position, item)["strict_reciprocal_families"] == 0
    return {"test_data_independent_invented_only": True, "fixture_fit_views": 4, "checks": checks,
            "nonzero_symmetric_exact_mirror_and_transpose_checks": True, "wrong_target_control": True,
            "position_control": True}


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        print(json.dumps(verify(), sort_keys=True, allow_nan=False))
