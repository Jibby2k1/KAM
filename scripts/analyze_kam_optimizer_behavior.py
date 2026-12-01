#!/usr/bin/env python3
"""Decompose the sealed optimizer result by skill, correctness and module."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

ARMS = ("K1", "T1")
POLICIES = ("adamw", "radam")
LATE = (2048, 3072, 4096)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def probability_metrics(loss, correct, choices):
    target = np.exp(-loss)
    assert np.all(target[correct] >= 1/choices-1e-6)
    assert np.all(target[~correct] <= .5+1e-6)
    # If incorrect, the missing top confidence is no smaller than the target
    # probability or the average remaining mass, and no larger than that mass.
    lower = np.where(correct, target, np.maximum(target, (1-target)/(choices-1)))
    upper = np.where(correct, target, 1-target)
    accuracy = float(np.mean(correct))
    return {
        "nll": float(loss.mean()),
        "accuracy": accuracy,
        "mean_target_probability": float(target.mean()),
        "mean_top_confidence_minus_accuracy_bounds": [
            float(lower.mean()-accuracy), float(upper.mean()-accuracy)
        ],
    }


def cell(alo, aro, rlo, rro, choices):
    delta = rlo-alo
    adam_target, radam_target = np.exp(-alo), np.exp(-rlo)
    per_seed = delta.mean(axis=1)
    groups = {}
    for name, scope in (
        ("both_correct", aro & rro),
        ("only_adamw_correct", aro & ~rro),
        ("only_radam_correct", ~aro & rro),
        ("both_incorrect", ~aro & ~rro),
    ):
        count = int(scope.sum())
        groups[name] = {
            "episodes_across_paired_seeds": count,
            "fraction": count/scope.size,
            "nll_delta_conditional": float(delta[scope].mean()) if count else None,
            "nll_delta_contribution": float(delta[scope].sum()/scope.size),
            "target_probability_conditional": {
                "adamw": float(adam_target[scope].mean()) if count else None,
                "radam": float(radam_target[scope].mean()) if count else None,
            },
        }
    assert np.isclose(sum(g["nll_delta_contribution"] for g in groups.values()), delta.mean())
    assert np.isclose(groups["only_radam_correct"]["fraction"]-groups["only_adamw_correct"]["fraction"],
                      rro.mean()-aro.mean())
    return {
        "adamw": probability_metrics(alo, aro, choices),
        "radam": probability_metrics(rlo, rro, choices),
        "nll_delta": float(delta.mean()), "nll_delta_by_seed": per_seed.tolist(),
        "accuracy_delta": float(rro.mean()-aro.mean()),
        "accuracy_delta_by_seed": (rro.mean(axis=1)-aro.mean(axis=1)).tolist(),
        "correctness_transitions": groups,
    }


def update_metrics(seeds, fits, arm):
    names = fits[seeds[0],arm,POLICIES[0]]["trace"][str(LATE[0])]["modules"]
    out = {}
    for group in sorted(names):
        figures = {}
        for metric in ("update_per_gradient", "update_per_weight"):
            by_step = {}
            for tick in LATE:
                vals = {
                    p: np.asarray([fits[s,arm,p]["trace"][str(tick)]["modules"][group][metric] for s in seeds])
                    for p in POLICIES
                }
                assert all(np.isfinite(v).all() and (v > 0).all() for v in vals.values())
                ratio = vals["radam"]/vals["adamw"]
                by_step[str(tick)] = {
                    "adamw_median": float(np.median(vals["adamw"])),
                    "radam_median": float(np.median(vals["radam"])),
                    "paired_radam_over_adamw_median": float(np.median(ratio)),
                    "paired_radam_over_adamw_by_seed": ratio.tolist(),
                }
            figures[metric] = by_step
        out[group] = figures
    return out


def analyze(receipts, output):
    base = receipts/"ld-mixed-optimizer-summary.json"
    manifest = receipts/"ld-mixed-optimizer-manifest.json"
    archive = receipts/"ld-mixed-optimizer-test-outcomes.json.gz"
    summary, lock = (json.loads(p.read_bytes()) for p in (base,manifest))
    assert summary["manifest_sha256"] == digest(manifest)
    raw = json.loads(gzip.decompress(archive.read_bytes()))
    seeds, widths = lock["test_seeds"], lock["widths"]
    tasks = summary["cells"]["K1-adamw"]["tasks"]
    assert len(raw) == len(seeds)*len(ARMS)*len(POLICIES)
    fits, hashes = {}, {}
    for s in seeds:
        for a in ARMS:
            for p in POLICIES:
                key = f"ld-opt-test-{a}-{p}-{s}"
                body = raw[key].encode()
                signature = sha256(body).hexdigest()
                assert signature == summary["raw_sha256"][key]
                row = json.loads(body)
                assert (row["arm"],row["optimizer"],row["seed"]) == (a,p,s)
                assert len(row["fits"]) == 1
                fits[s,a,p] = row["fits"][0]
                hashes[key] = signature
    covariates = {}
    for w in map(str,widths):
        for t in tasks:
            stats = {}
            for a in ARMS:
                vals = [np.asarray([fits[s,a,p]["test"][w][t][m] for s in seeds])
                        for p in POLICIES for m in ("loss","right")]
                assert np.isfinite(vals[0]).all() and np.isfinite(vals[2]).all()
                assert vals[1].dtype == vals[3].dtype == bool
                stats[a] = cell(*vals, choices=8)
            stacked = np.array([stats[a]["nll_delta_by_seed"] for a in ARMS])
            interaction = stacked[0] - stacked[1]
            stats["interaction"] = {"nll_delta": float(interaction.mean()),
                                    "nll_delta_by_seed": interaction.tolist(),
                                    "contribution_to_macro_interaction": float(interaction.mean()/len(widths)/len(tasks))}
            covariates.setdefault(w,{})[t] = stats
    effects = np.asarray([c["interaction"]["nll_delta_by_seed"] for v in covariates.values() for c in v.values()])
    signed = effects.mean(axis=0)
    assert np.allclose(signed, summary["primary"]["by_seed"], rtol=0, atol=1e-14)
    assert np.isclose(signed.mean(), summary["primary"]["delta"], rtol=0, atol=1e-14)
    output.write_text(json.dumps({
        "protocol": "kam-ld10-mixed-optimizer-behavior-v1",
        "input_summary_sha256": digest(base), "manifest_sha256": digest(manifest),
        "source_sha256": digest(Path(__file__)), "raw_sha256": hashes,
        "test_seeds": seeds,
        "table": covariates,
        "registered_interaction_reconstructed": {
            "nll_delta": float(signed.mean()), "nll_delta_by_seed": signed.tolist(),
            "leave_one_seed_out": {str(s):float(np.delete(signed,i).mean()) for i,s in enumerate(seeds)},
        },
        "module_update_metrics": {a: update_metrics(seeds, fits, a) for a in ARMS},
        "scope": [
            "Descriptive analysis of the existing tuned optimizer treatment, with no new fit or decision rule.",
            "Paired correctness-defined strata are selected by both model predictions. The contribution to NLL is exact, but the strata are not a causal or unconditional calibration comparison.",
            "Raw scores provide gold-label probability and correctness. Top confidence equals gold probability on correct predictions; on other predictions only a range is identified.",
            "The bank group combines keys, values and global vectors. Norm ratios describe different fitted trajectories and do not attribute score changes to any module.",
        ],
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    analyze(args.receipts,args.output)
