#!/usr/bin/env python3
"""Score matched curriculum order and forgetting without mixing exposure budgets."""

import argparse
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_ordering import ARMS, MODES, PANEL, PROTOCOL, SEEDS, STEP_BATCH, STEPS, TASKS, WIDTH, WIDTHS, file_hash
from prepare_kam_qasper_sufficiency import read

SUMMARY = "kam-ld11-mixed-ordering-summary-v1"


def summarize(work, output):
    manifest = work/"manifest.json"
    lock = read(manifest)
    assert lock["protocol"] == PROTOCOL and lock["same_batch_set_for_every_mode"]
    assert lock["matched_homogeneous_batches"] and lock["practical_nll_change"] == .02
    entries, hashes = {}, {}
    manifest_sha = file_hash(manifest)
    for arm in ARMS:
        for seed in SEEDS:
            path = work/f"{arm}-{seed}"/"outcome.json"
            receipt = read(path)
            assert receipt["protocol"] == PROTOCOL and receipt["manifest_sha256"] == manifest_sha
            assert receipt["arm"] == arm and receipt["seed"] == seed
            for mode in MODES:
                r = receipt["modes"][mode]
                ctl = lock["schedules"][str(seed)][mode]
                assert r["order_sha256"] == ctl["order_sha256"] and r["major_phase_end"] == ctl["major_phase_end"]
                assert r["ordered_tasks"] == ctl["declared_order"]
                assert r["steps"] == STEPS and r["examples"] == STEPS * STEP_BATCH
                assert all(str(s) in r["checkpoints"] for s in r["major_phase_end"].values())
                entries[arm, seed, mode] = r
            hashes[f"ld-order-{arm}-{seed}"] = file_hash(path)
    hardware, parameters = set(), {}
    for s in SEEDS:
        a, b = (read(work/f"{arm}-{s}"/"outcome.json") for arm in ARMS)
        assert a["train_data_sha256"] == b["train_data_sha256"]
        assert abs(a["params"] - b["params"])/a["params"] < .005
        hardware.update((a["gpu"], b["gpu"]))
        parameters.update({a["arm"]: a["params"], b["arm"]: b["params"]})
    assert len(hardware) == 1

    boot = np.random.default_rng(744151).integers(PANEL, size=(len(TASKS), 10000, PANEL))

    def expected(grouped):
        per_seed, profile = {}, []
        for i, task in enumerate(TASKS):
            draws = grouped[task]
            assert all(len(x) == PANEL for x in draws.values())
            profile.append(np.mean(list(draws.values()), axis=0)[boot[i]].mean(1))
            for seed, row in draws.items():
                per_seed.setdefault(seed, []).append(float(np.mean(row)))
        sample = np.mean(profile, axis=0)
        values = [float(np.mean(per_seed[seed])) for seed in SEEDS]
        return {"delta": float(np.mean(values)), "ci95": np.quantile(sample, [.025, .975]).tolist(), "by_seed": values}

    def passes(metrics):
        return (metrics["delta"] <= -.02 and metrics["ci95"][1] < 0
                and sum(v < 0 for v in metrics["by_seed"]) >= 3)

    scores, comparisons = {}, {}
    for arm in ARMS:
        scores[arm], comparisons[arm] = {}, {}
        for mode in MODES:
            runs = [entries[arm, seed, mode] for seed in SEEDS]
            scores[arm][mode] = {
                "train_seconds": [r["training_seconds"] for r in runs],
                "peak_gpu_bytes": [r["peak_gpu_bytes"] for r in runs],
                "test": {str(w): {t: {name: float(np.mean([r["test"][str(w)][t][name] for r in runs]))
                                      for name in ("accuracy", "nll")} for t in TASKS} for w in WIDTHS},
            }
        for m in ("replay", "shuffled", "round-robin", "reverse"):
            comparisons[arm][m] = {}
            for w in WIDTHS:
                width = str(w)
                paired = {t: {seed: np.asarray(entries[arm, seed, m]["test"][width][t]["loss"])
                              - entries[arm, seed, "blocked"]["test"][width][t]["loss"] for seed in SEEDS}
                          for t in TASKS}
                metric = expected(paired)
                comparisons[arm][m][width] = metric | {"passed": passes(metric)}

    forgetting = {}
    for mode in ("blocked", "reverse", "replay"):
        changes = {arm: {task: {} for task in TASKS} for arm in ARMS}
        for arm in ARMS:
            for seed in SEEDS:
                cell = entries[arm, seed, mode]
                for task in cell["old_tasks"]:
                    milestone = cell["major_phase_end"][task]
                    before = cell["development"][str(milestone)][task]["loss"]
                    after = cell["development"][str(STEPS)][task]["loss"]
                    changes[arm][task][seed] = np.asarray(after) - before
        assert all(len(c) == 3 for group in changes.values() for c in group.values())
        differential = {task: {seed: row - changes["T1"][task][seed]
                               for seed, row in changes["K1"][task].items()} for task in TASKS}
        metric = expected(differential)
        forgetting[mode] = {"estimate_by_arm": {arm: expected(group) for arm, group in changes.items()},
                            "K1_minus_T1": metric | {"passed": passes(metric)}}

    write_json(output, {
        "protocol": SUMMARY, "manifest_sha256": manifest_sha, "raw_sha256": hashes,
        "gpu": next(iter(hardware)), "stored_parameters": parameters, "independent_test_rows_per_task": PANEL,
        "contrasts_vs_blocked": comparisons, "old_skill_end_to_final_development_losses": forgetting,
        "fit_cost_and_heldout": scores, "bootstrap": "common episode resamples within each task, conditional on four seeds",
        "interpretation": "same complete homogeneous batch multiset; replay phase measurement precedes its withheld quarter",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    summarize(a.work, a.output)
