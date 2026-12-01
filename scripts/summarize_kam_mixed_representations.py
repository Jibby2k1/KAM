#!/usr/bin/env python3
"""Link held-out probe subspaces to measured output effects in the same models."""

import argparse
from pathlib import Path

import numpy as np

from analyze_kam_mixed_representations import AGES, POS, PROTOCOL
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ARMS,PANEL,SEEDS,TASKS,file_hash
from prepare_kam_qasper_sufficiency import read


def summarize(work,training,output):
    parent = work/"manifest.json"
    manifest = read(parent)
    done = read(training)
    assert done["manifest_sha256"] == file_hash(parent)
    rows,raw = {},{}
    for arm in ARMS:
        for seed in SEEDS:
            p = work/f"ld-representation-{arm}-{seed}.json"
            row = read(p)
            assert row["protocol"]==PROTOCOL and row["fit_manifest_sha256"]==file_hash(parent)
            assert row["checkpoint_ages"]==list(AGES) and row["seed"]==seed and row["arm"]==arm
            assert row["fit_outcomes_sha256"]==done["raw_sha256"][f"ld-acquisition-{arm}-{seed}"]
            rows[arm,seed] = row
            raw[p.stem] = file_hash(p)
    assert len({x["gpu"] for x in rows.values()})==1
    for arm in ("K0","K1"):
        for seed in SEEDS:
            for task in TASKS:
                z0 = rows["T0",seed]["summary"]["0"][task]
                kz = rows[arm,seed]["summary"]["0"][task]
                assert all(abs(z0[p]["effective_rank"]-kz[p]["effective_rank"])<1e-10 for p in POS)
    geometry = {}
    for arm in ARMS:
        measurements = [rows[arm,seed]["summary"] for seed in SEEDS]
        geometry[arm] = {}
        for age in AGES:
            stages = {}
            for task in TASKS:
                stages[task] = {}
                for place in POS:
                    samples = [x[str(age)][task][place] for x in measurements]
                    stages[task][place] = {
                        name:float(np.mean([u[name] for u in samples])) for name in
                        ("effective_rank","participation_ratio","top_eigenvalue_share","linear_cka_from_init",
                         "mean_squared_top8_cosine_from_init")}
                    stages[task][place]["probe_accuracy"] = float(np.mean([r["heldout_linear_probe"]["accuracy"] for r in samples]))
                    stages[task][place]["probe_mse"] = float(np.mean([r["heldout_linear_probe"]["mse"] for r in samples]))
            geometry[arm][str(age)] = stages
    rng = np.random.default_rng(658607)
    draw = rng.integers(PANEL,size=(10000,PANEL))

    def interval(x):
        return {"delta":float(x.mean()),"ci95":np.quantile(x.mean(0)[draw].mean(1),[.025,.975]).tolist(),
                "by_seed":x.mean(1).tolist()}

    causal = {}
    for skill in TASKS:
        effect = {}
        causal[skill] = {}
        for arm in ARMS:
            info = [rows[arm,seed]["interventions"][skill] for seed in SEEDS]
            mapped = {name:np.asarray([r["conditions"][name]["pointwise_nll"] for r in info])
                      for name in ("intact","probe_removed","random_removed")}
            assert all(x.shape==(len(SEEDS),PANEL) for x in mapped.values())
            effect[arm] = mapped["probe_removed"]-mapped["random_removed"]
            causal[skill][arm] = {
                "probe_minus_intact":interval(mapped["probe_removed"]-mapped["intact"]),
                "random_minus_intact":interval(mapped["random_removed"]-mapped["intact"]),
                "probe_minus_random":interval(effect[arm]),
                "mean_l2_displacement":float(np.mean([r["mean_displacement_l2"] for r in info])),
            }
        causal[skill]["K1_minus_T1_effect"] = interval(effect["K1"]-effect["T1"])
    write_json(output,{"protocol":"kam-ld02-mixed-hidden-summary-v1","fit_manifest_sha256":file_hash(parent),
                       "fit_summary_sha256":file_hash(training),"raw_sha256":raw,"geometry":geometry,
                       "causal_matched_subspaces":causal,"reported_width":manifest["width"],
                       "replayed_public_checkpoints":True,"fixed_probe_ridge_penalty":.1,
                       "uncertainty_conditional_on_seed_pairs":True})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("training",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    summarize(args.work,args.training,args.output)
