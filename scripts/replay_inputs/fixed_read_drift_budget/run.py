"""Measure progress subject to a uniform top-eight old-read drift cap."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

import numpy as np

TOP = 8
OLD = 32
WIDTH = 64
TOL = 2e-12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extremes(values, size):
    order = np.argsort(values, kind="stable")
    return order[:size], order[-size:]


def verify_extremes():
    fixture = np.random.default_rng(15277)
    choices = np.array(list(itertools.combinations(range(16), 4)))
    for trial in range(24):
        values = fixture.normal(size=16) if trial % 2 else fixture.integers(-3, 4, size=16)
        means = np.mean(values[choices], axis=1)
        small, large = extremes(values, 4)
        assert np.isclose(np.min(means), np.mean(values[small]), atol=1e-15, rtol=0)
        assert np.isclose(np.max(means), np.mean(values[large]), atol=1e-15, rtol=0)
    return len(choices) * 24


def fixture(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(WIDTH)
    old = order[:OLD]
    reads = np.zeros((32, WIDTH))
    for group in range(4):
        reads[group, old[group * TOP:(group + 1) * TOP]] = 1 / TOP
    for row in reads[4:]:
        row[rng.choice(old, TOP, replace=False)] = 1 / TOP
    sampled = np.array([rng.choice(old, TOP, replace=False) for _ in range(256)])
    b = np.zeros(WIDTH)
    b[rng.choice(old, TOP - 1, replace=False)] = 1 / TOP
    b[order[OLD]] = 1 / TOP
    return old, reads, sampled, b, rng.normal(size=WIDTH)


def blend(old, observed, sampled, b, start, budgets):
    _, singular, vectors = np.linalg.svd(observed, full_matrices=False)
    basis = vectors[singular > singular[0] * 1e-10].T
    shared = np.zeros(WIDTH)
    shared[old] = b[old]
    novel = b - shared
    projected = shared - basis @ (basis.T @ shared)
    assert np.max(np.abs(projected[np.setdiff1d(np.arange(WIDTH), old)])) < TOL
    projected[np.setdiff1d(np.arange(WIDTH), old)] = 0
    assert np.max(np.abs(observed @ projected)) < TOL
    if np.linalg.norm(projected) < TOL:
        projected[:] = 0
    influence_novel = float(b @ novel)
    influence_shared = float(b @ projected)
    assert abs(influence_shared - projected @ projected) < TOL
    lowest, highest = extremes(projected[old], TOP)
    extreme_reads = old[np.array([lowest, highest])]
    max_projected = float(np.max(np.abs(np.mean(projected[extreme_reads], axis=1))))
    eta = .8 / (b @ b)
    target = b @ start + 1
    result = []
    last_steps = 129
    for budget in budgets:
        denominator = max_projected - budget * influence_shared
        alpha = 1.0 if denominator <= 0 else min(1.0, budget * influence_novel / denominator)
        direction = novel + alpha * projected
        influence = influence_novel + alpha * influence_shared
        rate = 1 - eta * influence
        assert 0 <= rate < 1
        limit = direction / influence
        predicted_worst = alpha * max_projected / influence
        limit_worst = np.max(np.abs(np.mean(limit[extreme_reads], axis=1)))
        assert abs(limit_worst - predicted_worst) < TOL
        assert predicted_worst <= budget + TOL
        if alpha < 1:
            assert abs(predicted_worst - budget) < TOL
            higher = (alpha + 1) / 2
            assert higher * max_projected / (influence_novel + higher * influence_shared) > budget
        values = start.copy()
        steps = None
        error = 0.0
        for age in range(129):
            residual = b @ values - target
            error = max(error, abs(residual + rate ** age))
            if steps is None and abs(residual) <= .01:
                steps = age
            if age < 128:
                values -= eta * residual * direction
        change = values - start
        assert error < TOL and steps is not None and steps <= last_steps
        last_steps = steps
        assert np.max(np.abs(observed @ change)) < TOL
        sampled_drift = np.mean(change[sampled], axis=1)
        realized_worst = np.max(np.abs(np.mean(change[extreme_reads], axis=1)))
        assert realized_worst <= budget + TOL
        assert np.max(np.abs(sampled_drift)) <= realized_worst + TOL
        assert abs(realized_worst - predicted_worst * (1 - rate ** 128)) < TOL
        result.append(dict(budget=budget, alpha=alpha, updates=steps, certified_worst=predicted_worst,
                           sampled_rms=float(np.sqrt(np.mean(sampled_drift**2))), largest_path_error=error))
    return len(basis.T), result


def main(output):
    work = Path(__file__).resolve().parent
    lock = json.loads((work / "lock.json").read_bytes())
    assert digest(work / "protocol.json") == lock["protocol_sha256"]
    assert digest(Path(__file__)) == lock["code_sha256"]
    plan = json.loads((work / "protocol.json").read_bytes())
    exhaustive = verify_extremes()
    rows = []
    for seed in plan["seeds"]:
        old, reads, sampled, b, start = fixture(seed)
        for count in plan["observed_constraints"]:
            rank, results = blend(old, reads[:count], sampled, b, start, plan["drift_budgets"])
            rows.append(dict(seed=seed, count=count, rank=rank, results=results))
    total = {}
    for count in plan["observed_constraints"]:
        subset = [row for row in rows if row["count"] == count]
        total[count] = []
        for index, budget in enumerate(plan["drift_budgets"]):
            cells = [row["results"][index] for row in subset]
            updates = [row["updates"] for row in cells]
            total[count].append(dict(budget=budget, updates_median=median(updates),
                                     updates_range=[min(updates), max(updates)],
                                     worst_drift_max=max(row["certified_worst"] for row in cells),
                                     sample_rms_median=median(row["sampled_rms"] for row in cells)))
    result = dict(generated=True, lock_sha256=digest(work / "lock.json"), records=rows,
                  exhaustive_support_checks=exhaustive, summaries=total)
    with output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(total, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
