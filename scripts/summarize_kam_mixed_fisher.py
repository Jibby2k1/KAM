#!/usr/bin/env python3
"""Retain causal response, fitted geometry and the finite-difference check."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_mixed_fisher import AGES, ARMS, PROTOCOL, SEEDS, SPLITS, TASK_IDS, TASKS, file_hash
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals


def summarize(work, output):
    lock = work/"manifest.json"
    p = read(lock)
    assert p["protocol"] == PROTOCOL
    signature = file_hash(lock)
    receipt, cells = {}, {}
    for a in ARMS:
        for seed in SEEDS:
            path = work/f"ld-mixed-fisher-{a}-{seed}.json"
            data = read(path)
            assert (data["protocol"], data["arm"], data["seed"], data["manifest_sha256"]) == (PROTOCOL, a, seed, signature)
            assert len(data["results"]) == len(AGES)*2*len(TASK_IDS)
            receipt[path.stem] = file_hash(path)
            cells[a, seed] = data["results"]
    results = {}
    episode_count = SPLITS["test"][2]
    rng = np.random.default_rng(891711)
    draw = rng.integers(episode_count, size=(10000, episode_count))
    fit_draw = rng.integers(len(SEEDS), size=(len(draw), len(SEEDS)))
    for a in ARMS:
        for name in cells[a, SEEDS[0]]:
            rows = [cells[a, seed][name] for seed in SEEDS]
            response = {}
            for direction in rows[0]["responses"]:
                info = [r["responses"][direction] for r in rows]
                response[direction] = {m: np.asarray([r[m] for r in info], dtype=float)
                                       for m in ("predictive_kl", "gold_nll_delta")}
                assert all(m.shape == (len(SEEDS), episode_count) for m in response[direction].values())
            fisher = response["fisher"]["predictive_kl"]
            ratios = {}
            for d in ("random", "covariance", "low_fisher", "centered_agop"):
                compare = response[d]["predictive_kl"]
                typical = fisher.mean(axis=0)[draw].mean(axis=1)/compare.mean(axis=0)[draw].mean(axis=1)
                numerator = fisher[fit_draw[:, :, None], draw[:, None, :]].mean(axis=(1,2))
                denominator = compare[fit_draw[:, :, None], draw[:, None, :]].mean(axis=(1,2))
                assert min(denominator) > 0
                ratios[d] = {"mean": float(fisher.mean()/compare.mean()),
                             "by_seed": (fisher.mean(axis=1)/compare.mean(axis=1)).tolist(),
                             "fixed_seed_ci95": np.quantile(typical, [.025, .975]).tolist(),
                             "joint_ci95": np.quantile(numerator/denominator, [.025, .975]).tolist()}
            results.setdefault(a, {})[name] = {
                "mean_kl_and_gold_nll": {d: {m: float(vals.mean()) for m,vals in v.items()}
                                         for d,v in response.items()},
                "fisher_kl_ratios": ratios,
                "fisher_vs_random_gold_nll": paired_intervals(
                    response["fisher"]["gold_nll_delta"]-response["random"]["gold_nll_delta"], 891713),
                "effective_ranks": {k: [r["spectra"][k]["effective_rank"] for r in rows]
                                    for k in rows[0]["spectra"]},
                "trace": {k: [r["spectra"][k]["trace"] for r in rows] for k in rows[0]["spectra"]},
                "alignment_with_fisher": {k: [r["angles"][k] for r in rows] for k in rows[0]["angles"]},
                "approximation_overlap": [r["estimated_fisher_alignment"] for r in rows],
                "finite_difference_relative_error": [r["vjp_directional_relative_l2_error"] for r in rows],
                "finite_difference_largest_absolute_error": max(r["vjp_directional_max_abs_error"] for r in rows),
            }
    primary = {a: results[a]["4096-0-association"]["fisher_kl_ratios"]["random"] for a in ARMS}
    gate = {a: v["mean"] >= p["threshold_ratio"] and v["joint_ci95"][0] > 1
            and sum(x > 1 for x in v["by_seed"]) >= 2 for a,v in primary.items()}
    write_json(output, {
        "protocol": "kam-ld08-mixed-fisher-summary-v1", "manifest_sha256": signature,
        "raw_sha256": receipt, "primary": primary, "primary_passed": gate, "table": results,
        "uncertainty": "same shared episode resamples and, separately, crossed paired fit-seed resampling",
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    summarize(a.work, a.output)
