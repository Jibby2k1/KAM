#!/usr/bin/env python3
"""Analyze the sealed optimizer comparison and retain tuning provenance."""

import argparse
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_optimizer import ARMS, OPTIMIZERS, PANEL, PROTOCOL, STEP_BATCH, STEPS, TASKS, TEST_SEEDS, WIDTHS, file_hash
from prepare_kam_qasper_sufficiency import read


def paired_macro(values, seed=875233):
    assert values.shape == (len(TEST_SEEDS), len(WIDTHS)*len(TASKS), PANEL)
    assert np.isfinite(values).all()
    rng = np.random.default_rng(seed)
    n_seeds, n_cells, n_episodes = values.shape
    fixed, refit = [], []
    mean_seed = values.mean(axis=0)
    cell = np.arange(n_cells)
    for _ in range(100):
        aleatory = rng.integers(n_episodes, size=(100, n_cells, n_episodes))
        seed_draw = rng.integers(n_seeds, size=(100, n_seeds))
        fixed.extend(mean_seed[cell[None, :, None], aleatory].mean(axis=(1, 2)))
        refit.extend(values[seed_draw[:, :, None, None], cell[None, None, :, None],
                            aleatory[:, None, :, :]].mean(axis=(1, 2, 3)))
    return {"delta": float(values.mean()), "by_seed": values.mean(axis=(1, 2)).tolist(),
            "episode_interval": np.quantile(fixed, [.025, .975]).tolist(),
            "seed_and_episode_interval": np.quantile(refit, [.025, .975]).tolist()}


def summarize(work, output):
    manifest = work/"manifest.json"
    selection = work/"selection.json"
    manifests = file_hash(manifest), file_hash(selection)
    p, selected = read(manifest), read(selection)
    assert p["protocol"] == selected["protocol"] == PROTOCOL
    assert selected["manifest_sha256"] == manifests[0]
    raw = {"ld-mixed-optimizer-selection": manifests[1], **selected["raw_sha256"]}
    for key, digest in selected["raw_sha256"].items():
        assert file_hash(work/f"{key}.json") == digest
    fits, gpus = {}, set()
    for seed in TEST_SEEDS:
        train_reference = None
        for a in ARMS:
            for o in OPTIMIZERS:
                path = work/f"ld-opt-test-{a}-{o}-{seed}.json"
                data = read(path)
                assert (data["protocol"], data["phase"], data["arm"], data["optimizer"], data["seed"]) == (
                    PROTOCOL, "test", a, o, seed)
                assert (data["manifest_sha256"], data["selection_sha256"]) == manifests
                assert data["steps"] == STEPS and data["labels"] == STEPS*STEP_BATCH and len(data["fits"]) == 1
                if train_reference is None:
                    train_reference = data["train_sha256"]
                assert train_reference == data["train_sha256"]
                row = data["fits"][0]
                assert row["rate"] == selected["selected"][f"{a}-{o}"]["rate"] and row["test"] is not None
                fits[seed, a, o] = row
                gpus.add(data["gpu"])
                raw[path.stem] = file_hash(path)
    assert len(gpus) == 1

    def extract(a, o, m):
        return np.asarray([[fits[s, a, o]["test"][str(w)][task][m] for w in WIDTHS for task in TASKS]
                           for s in TEST_SEEDS], dtype=float)

    contrast = {metric: {a: extract(a, "radam", metric)-extract(a, "adamw", metric)
                         for a in ARMS} for metric in ("loss", "right")}
    primary = paired_macro(contrast["loss"]["K1"]-contrast["loss"]["T1"])
    gate = (primary["delta"] <= -p["minimum_nll_gain"] and primary["episode_interval"][1] < 0
            and primary["seed_and_episode_interval"][1] < 0
            and sum(v < 0 for v in primary["by_seed"]) >= p["minimum_favorable_seeds"])
    write_json(output, {
        "protocol": "kam-ld10-mixed-optimizer-summary-v1", "manifest_sha256": manifests[0],
        "raw_sha256": raw, "gpu": next(iter(gpus)), "primary": primary, "primary_passed": bool(gate),
        "within_reader": {m: {a: paired_macro(v) for a, v in t.items()} for m,t in contrast.items()},
        "cells": {f"{a}-{o}": {
            "micro_averages": {m: extract(a, o, m).mean(axis=(0,2)).reshape(len(WIDTHS), len(TASKS)).tolist()
                               for m in ("loss", "right")},
            "widths": WIDTHS, "tasks": TASKS, "selected_rate": selected["selected"][f"{a}-{o}"]["rate"],
            "trace_by_seed": {str(s): fits[s, a, o]["trace"] for s in TEST_SEEDS},
            "allocated_peak_gpu_bytes": [fits[s, a, o]["allocated_peak_gpu_bytes"] for s in TEST_SEEDS],
        } for a in ARMS for o in OPTIMIZERS},
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    summarize(a.work, a.output)
