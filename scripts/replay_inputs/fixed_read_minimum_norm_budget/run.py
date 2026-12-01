"""Compare certified minimum-norm and blended fixed-read update endpoints."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import LinearConstraint, minimize


TOL = 2e-11


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build_fixture(seed, width=64, old_count=32, top=8):
    generator = np.random.default_rng(seed)
    old_count = int(old_count)
    novel_index = old_count
    observed = np.zeros((old_count, old_count))
    order = generator.permutation(old_count)
    partition_count = old_count // top
    for i, row in enumerate(observed[:partition_count]):
        row[order[i*top:(i+1)*top]] = 1 / top
    for row in observed[partition_count:]:
        row[generator.choice(old_count, top, replace=False)] = 1 / top
    new = np.zeros(width)
    new[generator.choice(old_count, top - 1, replace=False)] = 1 / top
    new[novel_index] = 1 / top
    starting = generator.normal(size=width)
    return observed, new, starting


def extreme_subsets(x, top):
    order = np.argsort(x, kind="stable")
    smallest = tuple(sorted(order[:top].tolist()))
    largest = tuple(sorted(order[-top:].tolist()))
    return [(-1, smallest), (1, largest)]


def maximum_drift(x, top):
    return max(sign * np.mean(x[list(subset)]) for sign, subset in extreme_subsets(x, top))


def cut_coefficients(basis, cuts):
    return np.stack([sign * np.mean(basis[list(subset)], axis=0) for sign, subset in cuts])


def optimize(basis, new_old, new_novel, top, cap, full=False):
    dimension = basis.shape[1]
    if dimension == 0 or cap == 0:
        return np.zeros(basis.shape[0]), 0.0, 0, 0.0, .5 / new_novel ** 2
    start = perf_counter()
    projected_b = new_old @ basis
    hessian = np.eye(dimension) + np.outer(projected_b, projected_b) / new_novel ** 2
    q = -projected_b / new_novel ** 2
    constant = .5 / new_novel ** 2

    def value(z):
        return .5 * (z @ z + ((1 - projected_b @ z) / new_novel) ** 2)

    def gradient(z):
        return hessian @ z + q

    cuts = []
    if full:
        cuts = [(sign, subset) for subset in combinations(range(basis.shape[0]), top)
                for sign in (-1, 1)]
    cut_set = set(cuts)
    z = np.linalg.solve(hessian, -q)
    best_lower = value(z) if not full else -np.inf
    for iteration in range(1, 257):
        if cuts:
            coefficients = cut_coefficients(basis, cuts)
            inclusive = LinearConstraint(coefficients, -np.inf, cap)
            predicted = np.max(coefficients @ z)
            if predicted > cap:
                z = z * (.999 * cap / predicted)
            result = minimize(lambda point: value(point) / constant, z,
                              jac=lambda point: gradient(point) / constant,
                              method="SLSQP", constraints=[inclusive],
                              options={"ftol": 1e-13, "maxiter": 500})
            assert result.success or (result.status == 8 and np.max(coefficients @ result.x)-cap <= TOL), (
                result.status, result.message, cap, dimension, iteration)
            z = result.x
            multipliers = constant * np.maximum(0, result.multipliers)
            rhs = q + coefficients.T @ multipliers
            best_lower = constant - cap * multipliers.sum() - .5 * rhs @ np.linalg.solve(hessian, rhs)
        x = basis @ z
        violation = maximum_drift(x, top) - cap
        if violation <= TOL:
            if violation > 0:
                z = z * cap / (cap + violation)
                x = basis @ z
            gap = (value(z) - best_lower) / max(1, value(z))
            assert -5e-12 <= gap <= 1e-7, (gap, cap, dimension, iteration)
            return x, float(gap), len(cuts), perf_counter() - start, float(best_lower)
        violated = [(sign, subset) for sign, subset in extreme_subsets(x, top)
                    if sign * np.mean(x[list(subset)]) > cap + TOL and (sign, subset) not in cut_set]
        assert violated, (cap, dimension, iteration, violation, full)
        cuts.extend(violated)
        cut_set.update(violated)
    raise RuntimeError("The fixed cutting-plane iteration count was exceeded")


def uniform_blend(basis, new_old, new_novel, top, cap):
    projected = basis @ (basis.T @ new_old)
    worst = maximum_drift(projected, top)
    benefit = projected @ new_old
    denominator = worst - cap * benefit
    alpha = 1 if denominator <= 0 else min(1, cap * new_novel ** 2 / denominator)
    return alpha * projected / (new_novel ** 2 + alpha * benefit)


def get_basis(observed):
    _, singular, vectors = np.linalg.svd(observed, full_matrices=True)
    rank = int(np.count_nonzero(singular > singular[0] * 1e-10))
    return rank, vectors[rank:].T


def endpoint(x, new):
    old_count = len(x)
    u = np.zeros_like(new)
    u[:old_count] = x
    u[old_count] = (1 - new[:old_count] @ x) / new[old_count]
    assert abs(new @ u - 1) < TOL
    return u


def check_update(x, new, initial, observed, top, cap):
    u = endpoint(x, new)
    norm2 = float(u @ u)
    eta = .8 / (new @ new)
    d = u / norm2
    assert abs(new @ d - d @ d) < TOL
    contraction = 1 - eta / norm2
    assert 0 <= contraction < 1
    drift = maximum_drift(x, top)
    assert drift <= cap + TOL
    assert np.max(np.abs(observed @ x)) < TOL
    target = new @ initial + 1
    values = initial.copy()
    first = None
    for age in range(129):
        residual = new @ values - target
        assert abs(residual + contraction ** age) < TOL
        if first is None and abs(residual) <= .01:
            first = age
        if age < 128:
            values -= eta * residual * d
    assert first is not None
    assert maximum_drift((values-initial)[:len(x)], top) <= cap + TOL
    assert np.max(np.abs(observed @ (values-initial)[:len(x)])) < TOL
    return {"steps": first, "limit_norm": float(np.sqrt(norm2)), "worst_drift": float(drift),
            "decay": float(contraction)}


def fixture():
    maximum_difference = 0.0
    for seed in (44203, 44237, 44257, 44263):
        observed, new, initial = build_fixture(seed, top=4, old_count=16)
        basis = get_basis(observed[:7])[1]
        for cap in (0.03, 0.09, 0.6):
            cutting = optimize(basis, new[:16], new[16], 4, cap)[0]
            enumerated = optimize(basis, new[:16], new[16], 4, cap, full=True)[0]
            diff = float(np.max(np.abs(cutting - enumerated)))
            maximum_difference = max(maximum_difference, diff)
            assert diff < 2e-6
            for solution in (cutting, enumerated):
                check_update(solution, new, initial, observed[:7], 4, cap)
    return {"cells": 12, "signed_subset_constraints_per_cell": 3640,
            "max_coordinate_difference": maximum_difference}


def fit_cells(protocol):
    results = []
    for seed in protocol["seeds"]:
        observed, new, initial = build_fixture(seed)
        for count in protocol["ranks"]:
            old = observed[:count]
            rank, basis = get_basis(old)
            for cap in protocol["drift_caps"]:
                minimum, gap, cuts, elapsed, lower = optimize(basis, new[:32], new[32], 8, cap)
                minimum_result = check_update(minimum, new, initial, old, 8, cap)
                blend = uniform_blend(basis, new[:32], new[32], 8, cap)
                blend_result = check_update(blend, new, initial, old, 8, cap)
                frozen = check_update(np.zeros(32), new, initial, old, 8, cap)
                assert minimum_result["limit_norm"] <= blend_result["limit_norm"] + 1e-8
                assert minimum_result["steps"] <= blend_result["steps"]
                results.append(dict(seed=seed, count=count, rank=rank, cap=cap, frozen=frozen,
                                    blend=blend_result, minimum=minimum_result, dual_lower=lower,
                                    relative_gap=gap, cuts=cuts, setup_seconds=elapsed))
    return results


def summarize(rows, protocol):
    groups = []
    for count in protocol["ranks"]:
        for cap in protocol["drift_caps"]:
            selected = [row for row in rows if row["count"] == count and row["cap"] == cap]
            saving = [row["blend"]["steps"] - row["minimum"]["steps"] for row in selected]
            groups.append(dict(count=count, cap=cap, blend=median(row["blend"]["steps"] for row in selected),
                               minimum=median(row["minimum"]["steps"] for row in selected),
                               median_paired_saving=median(saving), saving_range=[min(saving), max(saving)],
                               favorable=sum(x>0 for x in saving), largest_gap=max(row["relative_gap"] for row in selected)))
    primary = [row for row in groups if row["cap"] == .05 and row["count"] in (4, 16)]
    decision = all(row["median_paired_saving"] >= 5 and row["favorable"] >= 9 for row in primary)
    return groups, decision


def main(output):
    root = Path(__file__).resolve().parent
    lock = json.loads((root/"lock.json").read_bytes())
    assert digest(root/"protocol.json") == lock["protocol_sha256"] and digest(Path(__file__)) == lock["runner_sha256"]
    protocol = json.loads((root/"protocol.json").read_bytes())
    checks = fixture()
    values = fit_cells(protocol)
    groups, decision = summarize(values, protocol)
    timings = [{"seed": row["seed"], "count": row["count"], "cap": row["cap"],
                "setup_seconds": row.pop("setup_seconds")} for row in values]
    outcome = dict(lock_sha256=digest(root/"lock.json"), exhaustive=checks, rows=values,
                   groups=groups, primary_pass=decision, setup_timings=timings)
    with output.open("x") as handle:
        handle.write(json.dumps(outcome, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"primary_pass": decision, "summaries":groups}, sort_keys=True))


if __name__ == "__main__":
    argument = ArgumentParser(description=__doc__)
    argument.add_argument("output", type=Path)
    main(argument.parse_args().output)
