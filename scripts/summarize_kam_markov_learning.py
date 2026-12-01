#!/usr/bin/env python3
"""Pair developmental and held-out Markov comparisons by seed and episode."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from kam_learning_dynamics_markov import ARMS, CHECKPOINTS, PROTOCOL, SEEDS, hash_file
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

EFFECTS = (("K1","T1"), ("K0","T1"), ("K1","K0"), ("K1","T0"))
NATS = .01


def matched(seed_rows, arm, ref, cohort, width, indices):
    x = np.stack([np.asarray(r[arm]["test"][cohort]["results"][width]["model"]["kl_per_episode"])
                  - r[ref]["test"][cohort]["results"][width]["model"]["kl_per_episode"] for r in seed_rows])
    q = x.mean(axis=0)
    assert np.isfinite(q).all()
    return {"mean_nats":float(q.mean()), "paired_episode95":np.quantile(q[indices].mean(axis=1),(.025,.975)).tolist(),
            "by_seed_nats":x.mean(axis=1).tolist()}


def cost(receipt, config, training):
    # Logical forward multiply-add work. Backward adds a conventional factor of 2 for both
    # operand gradients. Non-matmul work, attention implementation and optimizer work are excluded.
    d, layers, width = config["dim"], config["layers"], training["context"]
    ff = config["ffn"]
    if receipt["arm"] == "T1":
        memory = 2*config["supports"]*d + d + 1
        ff += round(memory/(3*d+2))
    token = layers * (8*d*d + 6*d*ff) + 2*d*8
    if receipt["arm"].startswith("K"):
        token += layers*2*d*(config["supports"]+config["top_k"])
    pairs = width*(width+1)//2
    forward_per_example = token*width + layers*4*d*pairs
    return 3 * forward_per_example * training["batch"] * training["steps"]


def acquisition(rows, baseline):
    steps = [r["step"] for r in rows]
    values = np.array([r["validation"]["64"]["model"]["kl_mean"] for r in rows])
    comparisons = np.array([r["validation"]["64"][baseline]["kl_mean"] for r in rows])
    candidates = values < comparisons
    elapsed = next((steps[i] for i in range(len(steps)-2) if all(candidates[i:i+3])),None)
    return {"first_of_three_consecutive_steps":elapsed, "right_censored_at_step":steps[-1] if elapsed is None else None,
            "average_gap_nats":float(np.trapezoid(values, steps) / steps[-1]), "final_gap_nats":float(values[-1])}


def summarize(work, output):
    manifest = work/"ld-markov-manifest.json"
    smoke = work/"ld-markov-smoke.json"
    spec, ready = read(manifest), read(smoke)
    assert spec["protocol"] == ready["protocol"] == PROTOCOL
    assert ready["passed"] and ready["manifest_sha256"] == hash_file(manifest)
    assert ready["source_sha256"] == spec["source_sha256"]
    signed = {q.stem:hash_file(q) for q in (manifest,smoke)}
    paired = []
    groups = {}
    archived = {}
    coverage = set(spec["evaluation"]["validation_matrix_sha256"])
    for seed in SEEDS:
        pair = {}
        for arm in ARMS:
            path = work/f"ld-markov-{seed}-{arm}.json"
            r = read(path)
            signed[path.stem] = hash_file(path)
            assert (r["arm"],r["seed"],r["protocol"]) == (arm,seed,PROTOCOL)
            assert r["gpu"] == ready["gpu"] and r["torch"] == ready["torch"] and r["numpy"] == ready["numpy"]
            assert r["source_sha256"] == spec["source_sha256"] and r["manifest_sha256"] == hash_file(manifest)
            assert r["smoke_sha256"] == hash_file(smoke)
            assert tuple(q["step"] for q in r["validation"])==CHECKPOINTS
            assert r["tokens"] == spec["training"]["steps"]*spec["training"]["batch"]*spec["training"]["context"]
            assert r["total_parameters"] == ready["parameters"][arm]
            assert all(isinstance(q["snapshot_sha256"],str) and len(q["snapshot_sha256"])==64 for q in r["validation"])
            assert set(r["test"]) == {"primary","concentrated-prior","diffuse-prior"}
            for p, value in r["test"].items():
                ids = value["matrix_sha256"]
                assert len(ids) == len(set(ids)) == spec["evaluation"]["episodes"]
                if p in groups:
                    assert ids == groups[p]
                else:
                    assert not coverage & set(ids)
                    coverage.update(ids)
                    groups[p] = ids
            archival = {k:r[k] for k in ("tokens","total_parameters","trainable_parameters","active_parameters_budget",
                                          "timing","peak_allocated_bytes")}
            archival["diagnostic_training_flops_proxy"] = cost(r,spec["architecture"],spec["training"])
            archival["normalized_acquisition"] = {base:acquisition(r["validation"],base)
                                                   for base in ("uniform","unigram","laplace")}
            archival["key_trace"] = {str(q["step"]):{
                "gate_grad":q["groups"]["memory_gates"]["raw_gradient_l2_norm"],
                "key_grad":q["groups"]["memory_keys"]["raw_gradient_l2_norm"],
                "expert_grad":q["groups"]["memory_experts"]["raw_gradient_l2_norm"],
                "key_relative_drift":q["groups"]["memory_keys"]["cumulative_relative_l2_delta_from_initial"],
                "expert_relative_drift":q["groups"]["memory_experts"]["cumulative_relative_l2_delta_from_initial"],
                "mean_gate":q["memory"]["memory_gate_mean"],
                "visited": [layer["visited"] for layer in q["support_usage"]],
                "count_effective": [layer["count_effective"] for layer in q["support_usage"]],
                "weight_effective": [layer["weight_effective"] for layer in q["support_usage"]],
            } for q in r["validation"]} if arm.startswith("K") else {}
            archival["validation"] = [{k:q[k] for k in ("step","tokens","train_loss","validation")} for q in r["validation"]]
            archived[f"{seed}-{arm}"] = archival
            pair[arm] = r
        assert len({r["train_exposure_sha256"] for r in pair.values()}) == 1
        assert pair["K0"]["initial_state"] == pair["K1"]["initial_state"]
        assert all(q["key_hash"] == pair["K0"]["validation"][0]["key_hash"] for q in pair["K0"]["validation"])
        paired.append(pair)
    rng = np.random.default_rng(575310)
    count = spec["evaluation"]["episodes"]
    analysis = {}
    for cohort, width in product(groups, map(str,spec["evaluation"]["contexts"])):
        keys = paired[0]["T0"]["test"][cohort]["results"][width]
        sampled = rng.integers(0,count,size=(10000,count))
        analysis.setdefault(cohort,{})[width] = {
            "model_results":{arm:{
                metric:float(np.mean([p[arm]["test"][cohort]["results"][width]["model"][metric] for p in paired]))
                for metric in ("kl_mean","nll_mean","accuracy")} for arm in ARMS},
            "references":{key:{metric:keys[key][metric] for metric in ("kl_mean","nll_mean","accuracy")}
                          for key in ("oracle","unigram","laplace","uniform")},
            "comparisons":{f"{a}-vs-{b}":matched(paired,a,b,cohort,width,sampled) for a,b in EFFECTS},
        }
    final = analysis["primary"]["64"]["comparisons"]["K1-vs-T1"]
    go = final["mean_nats"] <= -NATS and final["paired_episode95"][1] < 0 and sum(x<0 for x in final["by_seed_nats"]) >= 2
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":signed,"heldout_matrix_groups":{p:len(ids) for p,ids in groups.items()},
                       "primary_gate":go,"heldout":analysis,"by_run":archived,"seeds":SEEDS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    summarize(a.work,a.output)
