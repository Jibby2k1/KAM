#!/usr/bin/env python3
"""Pair held-out outcomes at matched estimated arithmetic and equal token exposure."""

import argparse
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_arithmetic_match import PANEL, PROTOCOL, SEEDS, STEPS, TASKS, WIDTHS, file_hash
from prepare_kam_qasper_sufficiency import read

MODES = ("K1-full", "T1-full", "T1-arithmetic-matched")


def summarize(work, output):
    manifest = work/"manifest.json"
    plan = read(manifest)
    sig = file_hash(manifest)
    assert plan["protocol"] == PROTOCOL
    raw, records = {}, {}
    cut = plan["estimated_t1_equal_flops_steps"]
    n_steps = dict(zip(MODES, (STEPS, STEPS, cut), strict=True))
    for seed in SEEDS:
        path = work/f"ld-arithmetic-{seed}.json"
        r = read(path)
        assert r["manifest_sha256"] == sig and r["protocol"] == PROTOCOL and r["seed"] == seed
        assert {m: v["steps"] for m,v in r["test"].items()} == n_steps
        records[seed] = r
        raw[path.stem] = file_hash(path)
    gpus = {r["gpu"] for r in records.values()}
    assert len(gpus) == 1
    draw = np.random.default_rng(772421).integers(PANEL,size=(10000,PANEL))
    comparisons = {}
    for width in WIDTHS:
        w = str(width)
        comparisons[w] = {}
        for t in TASKS:
            tdata = {}
            for mode in ("T1-full", "T1-arithmetic-matched"):
                r = {}
                for field in ("right", "loss"):
                    pair = tuple(np.asarray([v["test"][m]["test"][w][t][field] for v in records.values()],dtype=float)
                                 for m in ("K1-full",mode))
                    difference = pair[0] - pair[1]
                    r[field] = {"K1": float(pair[0].mean()), "reference": float(pair[1].mean()),
                                "delta": float(difference.mean()), "per_seed": difference.mean(1).tolist(),
                                "ci95": np.quantile(difference.mean(0)[draw].mean(1),[.025,.975]).tolist()}
                tdata[mode] = r
            comparisons[w][t] = tdata
    budget = {k: {m: raw_count["K1" if m=="K1-full" else "T1"]["estimated_train_flops"] * n_steps[m]
                  for m in MODES} for k,raw_count in plan["per_update_accounting"].items()}
    gap = budget["causal_triangle"]["T1-arithmetic-matched"] - budget["causal_triangle"]["K1-full"]
    assert abs(gap) <= plan["per_update_accounting"]["causal_triangle"]["T1"]["estimated_train_flops"]/2
    write_json(output, {"protocol": "kam-ld00-mixed-arithmetic-summary-v1", "manifest_sha256": sig,
                       "raw_sha256": raw, "gpu": next(iter(gpus)), "budget_by_assumption": budget,
                       "primary": comparisons["80"]["association"]["T1-arithmetic-matched"]["right"],
                       "paired_contrasts": comparisons, "matched_hpg_training_time": {
                           mode: [r["test"][mode]["training_seconds"] for r in records.values()] for mode in MODES},
                       "paired_resampling": "test episodes conditional on three training seeds"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    summarize(args.work,args.output)
