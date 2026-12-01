#!/usr/bin/env python3
"""Summarize paired rotary replication and same-checkpoint bank ablations."""

import argparse
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_rotary_replication import ARMS, PANEL, PROTOCOL, SEEDS, STEP_BATCH, STEPS, TASKS, WIDTHS, file_hash
from prepare_kam_qasper_sufficiency import read


def paired_intervals(values, seed):
    """Resample shared episodes and optionally the paired fit-seed indices."""
    assert values.ndim == 2 and np.isfinite(values).all()
    rng = np.random.default_rng(seed)
    fits, episodes = values.shape
    episode_only, both = [], []
    average = values.mean(axis=0)
    for _ in range(100):
        episode_draw = rng.integers(episodes, size=(100, episodes))
        seed_draw = rng.integers(fits, size=(100, fits))
        episode_only.extend(average[episode_draw].mean(axis=1))
        both.extend(values[seed_draw[:, :, None], episode_draw[:, None, :]].mean(axis=(1, 2)))
    return {
        "delta": float(values.mean()), "per_seed": values.mean(axis=1).tolist(),
        "paired_episode_interval": np.quantile(episode_only, [.025, .975]).tolist(),
        "paired_seed_and_episode_interval": np.quantile(both, [.025, .975]).tolist(),
    }


def summarize(work, output):
    manifest = work/"manifest.json"
    lock = read(manifest)
    signature = file_hash(manifest)
    assert lock["protocol"] == PROTOCOL
    rows, raw_hashes = {}, {}
    for seed in SEEDS:
        train_reference = None
        for arm in ARMS:
            path = work/f"ld-rotary-{arm}-{seed}.json"
            r = read(path)
            assert r["protocol"] == PROTOCOL and r["manifest_sha256"] == signature
            assert r["seed"] == seed and r["arm"] == arm
            assert r["steps"] == STEPS and r["labels"] == STEPS*STEP_BATCH
            if train_reference is None:
                train_reference = r["train_data_sha256"]
            assert train_reference == r["train_data_sha256"]
            assert (r["disabled"] is not None) == arm.startswith("K")
            rows[seed, arm] = r
            raw_hashes[path.stem] = file_hash(path)
        measured = [rows[seed, a]["parameters"] for a in ("K1", "T1")]
        assert abs(measured[0]-measured[1])/max(measured) < .005
    gpu = {r["gpu"] for r in rows.values()}
    assert len(gpu) == 1

    def extract(arm, mode, width, task, metric):
        values = np.asarray([rows[s, arm][mode][str(width)][task][metric] for s in SEEDS],
                            dtype=np.float64)
        assert values.shape == (len(SEEDS), PANEL)
        return values

    def details(width, task, m):
        outcomes = {arm: extract(arm, "native", width, task, m) for arm in ARMS}
        direct = {a: outcomes[a]-extract(a, "disabled", width, task, m) for a in ("K0", "K1")}
        comparison = {
            "learned_bank_minus_widened": outcomes["K1"]-outcomes["T1"],
            "learned_bank_minus_fixed": outcomes["K1"]-outcomes["K0"],
            "learned_bank_minus_shared": outcomes["K1"]-outcomes["T0"],
            **{f"{a}_native_minus_disabled": val for a, val in direct.items()},
        }
        return {
            "absolute": {a: {"mean": float(val.mean()), "per_seed": val.mean(axis=1).tolist()}
                         for a, val in outcomes.items()},
            "contrasts": {k: paired_intervals(val, 855311) for k, val in comparison.items()},
        }

    results = {str(width): {t: {m: details(width, t, m) for m in ("right", "loss")}
                            for t in TASKS} for width in WIDTHS}
    target = results["112"]["delayed-copy"]["right"]["contrasts"]
    main, causal = (target[k] for k in ("learned_bank_minus_widened", "K1_native_minus_disabled"))

    def passed(result, minimum):
        return (result["delta"] >= minimum and result["paired_episode_interval"][0] > 0
                and result["paired_seed_and_episode_interval"][0] > 0
                and sum(x > 0 for x in result["per_seed"]) >= lock["minimum_positive_seeds"])

    write_json(output, {
        "protocol": "kam-ld04-06-mixed-rotary-replication-summary-v1",
        "manifest_sha256": signature, "raw_sha256": raw_hashes, "gpu": next(iter(gpu)),
        "primary": main, "primary_passed": passed(main, lock["primary_min_delta"]),
        "causal": causal, "causal_passed": passed(causal, lock["causal_min_delta"]),
        "results": results,
        "efficiency": {a: [{k: rows[s, a][k] for k in ("train_seconds", "training_peak_gpu_bytes", "parameters",
                                                      "translation_max_logit_error")} for s in SEEDS] for a in ARMS},
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    summarize(a.work, a.output)
