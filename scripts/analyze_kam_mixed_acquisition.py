#!/usr/bin/env python3
"""Summarize paired capability acquisition and held-out width transfer."""

import argparse
from pathlib import Path

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import AGES, ARMS, CENSORED_THRESHOLDS, LONG_WIDTH, PANEL, PROTOCOL, SEEDS, STEPS, TASKS, WIDTH, file_hash
from prepare_kam_qasper_sufficiency import read


def crossing(values, target):
    return next((age for i,age in enumerate(AGES[:-2]) if min(values[i:i+3])>=target),None)


def summary(work,output):
    manifest = work/"manifest.json"
    lock = read(manifest)
    assert lock["protocol"]==PROTOCOL and lock["one_token_counterfactuals_correct"]
    hashes, evidence = {},{}
    for seed in SEEDS:
        for arm in ARMS:
            stem = f"{arm}-{seed}"
            file = work/stem/"outcome.json"
            hashes[f"ld-acquisition-{stem}"] = file_hash(file)
            row = read(file)
            assert row["protocol"]==PROTOCOL and row["manifest_sha256"]==file_hash(manifest)
            assert row["arm"]==arm and row["seed"]==seed and row["steps"]==STEPS
            assert sorted(map(int,row["trace"]))==list(AGES)
            assert len(set(x["checkpoint_sha256"] for x in row["trace"].values()))==len(AGES)
            evidence[seed,arm] = row
        assert all(evidence[seed,ARMS[0]]["train_sample_sha256"]==evidence[seed,arm]["train_sample_sha256"]
                   for arm in ARMS[1:])
    kinds = {r["gpu"] for r in evidence.values()}
    assert len(kinds)==1
    marks = {}
    times = {}
    start_gates = {}
    first_support_gradients = {}
    for arm in ARMS:
        rows = [evidence[seed,arm] for seed in SEEDS]
        marks[arm] = {}
        times[arm] = {
            "seconds":[r["trace"][str(STEPS)]["train_seconds"] for r in rows],
            "diagnostic_seconds":[r["measure_seconds"] for r in rows],
            "peak_gpu_bytes":[r["peak_gpu_bytes"] for r in rows],
            "params":[r["params"] for r in rows],
        }
        assert len(set(times[arm]["params"])) == 1
        if arm.startswith("K"):
            start_gates[arm] = [r["trace"]["0"]["gates"] for r in rows]
            first_support_gradients[arm] = [r["gradients"]["1"] for r in rows]
            assert all(all(v==0. for v in seed) for seed in start_gates[arm])
        for w in (str(WIDTH),str(LONG_WIDTH)):
            marks[arm][w] = {}
            for task in TASKS:
                metric = "oracle_gain_from_uniform" if task=="transition" else "accuracy"
                thresholds = (.02,.05,.10) if task=="transition" else CENSORED_THRESHOLDS
                traces = [[r["trace"][str(age)]["validation"][w][task][metric] for age in AGES] for r in rows]
                marks[arm][w][task] = {
                    "validation_metric":metric,"validation_by_seed":traces,
                    "crossing_update":{str(c):[crossing(u,c) for u in traces] for c in thresholds},
                    "test_mean_nll":float(np.mean([r["test"][w][task]["nll"] for r in rows])),
                    "test_mean_accuracy":float(np.mean([r["test"][w][task]["accuracy"] for r in rows])),
                }
    rng = np.random.default_rng(658793)
    estimates = {}
    draws = rng.integers(PANEL,size=(10000,PANEL))
    for w in (str(WIDTH),str(LONG_WIDTH)):
        estimates[w] = {}
        for task in TASKS:
            metrics = ("oracle_kl_by_episode","loss","right") if task=="transition" else ("loss","right")
            comparators = (("K1","T1"),("K1","T0"),("K1","K0"))
            estimates[w][task] = {}
            for new,old in comparators:
                outcomes = {}
                for metric in metrics:
                    changes = np.stack([np.asarray(evidence[seed,new]["test"][w][task][metric],dtype=float)
                                        -np.asarray(evidence[seed,old]["test"][w][task][metric],dtype=float)
                                        for seed in SEEDS])
                    assert changes.shape==(len(SEEDS),PANEL)
                    block = changes.mean(0)
                    outcomes[metric] = {"delta":float(block.mean()),"interval":np.quantile(block[draws].mean(1),[.025,.975]).tolist(),
                                        "by_seed":changes.mean(1).tolist()}
                estimates[w][task][f"{new}_minus_{old}"] = outcomes
    main = estimates[str(LONG_WIDTH)]["association"]["K1_minus_T1"]["right"]
    gate = main["delta"]>=.03 and main["interval"][0]>0. and sum(x>0. for x in main["by_seed"])>=2
    write_json(output,{"protocol":"kam-ld01-mixed-capability-acquisition-summary-v1",
                       "manifest_sha256":file_hash(manifest),"raw_sha256":hashes,"gpu":next(iter(kinds)),
                       "status":"complete","seeds":SEEDS,"corpus_separated_by_generation_seed":True,
                       "primary_passed":bool(gate),"primary":main,"reference_comparisons":estimates,
                       "skill_traces_and_endpoints":marks,"fit_profiles":times,
                       "zero_initial_gates":start_gates,"first_support_gradients":first_support_gradients,
                       "resampling":"episode bootstrap paired across arms; conditional on observed seeds"})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    a = parser.parse_args()
    summary(a.work,a.output)
