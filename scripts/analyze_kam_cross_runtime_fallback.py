#!/usr/bin/env python3
"""Replay protected-first second passes with independently normalized runtime scores."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_kam_single_presentation import pair_matrix
from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from summarize_kam_distant_ablation import continuous_interval

PROTOCOL = "kam-cross-runtime-second-pass-v1"
POLICIES = ("protected-swapped", "flash-same", "flash-swapped")


def audit_panel(visible, dense, offset, scale, threshold, cases):
    baseline = (visible - offset[0]) * np.array((-1, 1))
    flash = (dense - offset[1]) * np.array((-1, 1))
    fallback = (np.abs(baseline) <= threshold)
    decisions = {"protected-swapped": baseline + baseline[..., ::-1], "flash-same": flash,
                 "flash-swapped": baseline / scale[0] + flash[..., ::-1] / scale[1]}
    correct = {k: np.where(fallback, score, baseline) > 0 for k, score in decisions.items()}
    linked = np.array([r["anchored_foil"] for r in cases])
    family = np.array([r["family"] for r in cases])
    output = {}
    for cohort, keep in (("all", np.ones_like(linked)), ("linked", linked), ("unlinked", ~linked)):
        value = {k: c[:, keep].mean(-1) for k,c in correct.items()}
        control = value["protected-swapped"]
        output[cohort] = {"questions": int(keep.sum()), "fallback_rate": float(fallback[:, keep].mean()),
            "accuracy": {k: float(v.mean()) for k,v in value.items()},
            "relative_to_protected_swapped": {k: continuous_interval(value[k]-control, family[keep])
                                              for k in ("flash-same", "flash-swapped")}}
    return output


def summarize(archive_path, core_path, replay_path, old_path, mu_path, fresh_path):
    with gzip.open(archive_path, "rt") as f:
        raw = json.load(f)
    core, replay, hotpot, mu, fresh = map(read, (core_path, replay_path, old_path, mu_path, fresh_path))
    assert replay["source_summary_sha256"] == digest(core_path)
    assert replay["archive_sha256"] == digest(archive_path)
    fit_data = []
    for seed in SEEDS:
        key = f"eval-{seed}-protected-evidence"
        payload = raw[key].encode()
        audit = json.loads(payload)
        assert hashlib.sha256(payload).hexdigest() == core["raw_sha256"][key]
        assert audit["eval_manifest_sha256"] == list(map(digest, (mu_path, old_path, fresh_path)))
        fit_data.append(audit["outcomes"])
    result = {}
    for width, config in replay["offsets"].items():
        dev = hotpot["fixture"][width]["questions"]
        tests = {"musique": mu["fixture"][width]["questions"]}
        if width == "8192":
            tests["fresh_hotpot"] = fresh["questions"]
        assert all({x["id"] for x in dev}.isdisjoint(r["id"] for r in p) for p in tests.values())
        modes = ("protected","flash")
        offsets, scales = {}, {}
        for mode in modes:
            raw_dev = np.stack([pair_matrix(s[width][mode]["hotpot"], dev) for s in fit_data])
            fitted = np.asarray(config[f"protected-evidence_{mode}"]["offsets_by_seed"])[:,None,None]
            assert np.array_equal(np.median(raw_dev.mean(-1),axis=-1),fitted.ravel())
            offsets[mode] = fitted
            scales[mode] = np.median(np.abs(raw_dev-fitted), axis=(1,2))[:,None,None]
            assert min(scales[mode].ravel()) > 0
        thresh = np.asarray(config["protected-evidence_protected"]["margin_thresholds_by_seed"]["0.25"])[:,None,None]
        outcomes = {}
        for name, panel in tests.items():
            a,b = (np.stack([pair_matrix(row[width][m][name], panel) for row in fit_data]) for m in modes)
            data = audit_panel(a,b,[offsets[m] for m in modes],[scales[m] for m in modes],thresh,panel)
            reference = replay["outcomes"][width][name]["protected-evidence_protected"]["all"]["second_pass"]["0.25"]
            assert data["all"]["fallback_rate"] == reference["fallback_rate"]
            assert data["all"]["accuracy"]["protected-swapped"] == reference["accuracy"]
            outcomes[name] = data
        result[width] = {"scales_by_seed": {m: s.ravel().tolist() for m,s in scales.items()}, "panels": outcomes}
    return {"protocol": PROTOCOL, "outcomes": result, "calibration_sha256": digest(replay_path),
            "core_sha256": digest(core_path), "archive_sha256": digest(archive_path)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive_path","core_path","replay_path","old_path","mu_path","fresh_path","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    write_json(a.output,summarize(a.archive_path,a.core_path,a.replay_path,a.old_path,a.mu_path,a.fresh_path))
