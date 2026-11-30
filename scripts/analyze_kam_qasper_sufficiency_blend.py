#!/usr/bin/env python3
"""Lock and replay a single margin-plus-evidence score as a secondary diagnostic."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from fit_kam_qasper_sufficiency import (
    COMMON, FIELDS, MAX_CAL_LOSS, PROBE, SEED_CAL_LOSS, WINDOW, collect, matrix,
)
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import NATIVE, PROTOCOL, SEEDS, read
from summarize_kam_qasper_abstention import best, calibrated, sweep
from summarize_kam_qasper_open_answer import contrasts


def lock(work, manifest, fit_path):
    fit = read(fit_path)
    _, _, edited, _, _, _, training = collect(work, manifest, "train")
    assert fit["fit_panel"] == "train" and fit["raw_sha256"] == training
    coef = np.array(fit["weights"])
    pair = [item for seed in SEEDS for item in edited[seed].values()]
    probe_scale = float(np.median([abs(np.subtract(r["removed"], r["sham"]) @ coef) for r in pair]))
    margin_scale = float(np.median([abs(r["removed_margin"] - r["sham_margin"]) for r in pair]))
    assert probe_scale > 0 and margin_scale > 0
    alpha = .5 * margin_scale / probe_scale
    cases, records, _, _, runtime, _, calibration = collect(work, manifest, "calibration")
    native = np.array([r["cohort"] == NATIVE for r in cases])
    probe = matrix(cases, records, WINDOW, "features") @ coef + fit["bias"]
    margin = matrix(cases, records, WINDOW, "margin")
    base = {field: matrix(cases, records, WINDOW, field) for field in FIELDS}
    blended = margin + alpha * probe
    decision = best(sweep(base, blended, native), MAX_CAL_LOSS, SEED_CAL_LOSS)
    return {"protocol": PROTOCOL + "-blend", "fit_input": "train only", "cutoff_input": "calibration only",
            **runtime, "raw_sha256": training | calibration, "fit_sha256": digest(fit_path),
            "probe_weights": fit["weights"], "probe_bias": fit["bias"],
            "probe_weight": alpha, "probe_median_abs_edit_delta": probe_scale,
            "margin_median_abs_edit_delta": margin_scale, "choice": decision}


def replay(work, manifest, primary_choice_path, blend_path):
    blend = read(blend_path)
    choice = read(primary_choice_path)
    assert blend["manifest_sha256"] == choice["manifest_sha256"]
    assert blend["raw_sha256"] == choice["raw_sha256"]
    assert blend["probe_weights"] == choice["weights"] and blend["probe_bias"] == choice["bias"]
    cases, records, edits, _, _, _, hashes = collect(work, manifest, "test", primary_choice_path)
    native = np.array([r["cohort"] == NATIVE for r in cases])
    base = {field: matrix(cases, records, WINDOW, field) for field in FIELDS}
    marker = len(read(manifest)["abstention_ids"])
    margin = matrix(cases, records, WINDOW, "margin")
    score = matrix(cases, records, PROBE, "score")
    alpha = blend["probe_weight"]
    applied = calibrated(base, margin + alpha * score, blend["choice"]["threshold"], native, marker)
    common = calibrated(base, margin, choice["cutoffs"][COMMON]["threshold"], native, marker)
    mode = {}
    for label, reader in ((WINDOW, base), (COMMON, common), ("blend", applied)):
        mode[label] = {"native_rate": float(reader["abstained"][:, native].mean()),
                       "supported_f1": float(reader["answer_f1"][:, ~native].mean()),
                       "supported_false_abstention": float(reader["abstained"][:, ~native].mean())}
    labels = np.array([r["support_depth"] for r in cases])
    pairs = [[r for r in edits[seed].values()] for seed in SEEDS]
    qids = [r["question_id"] for r in cases if "views_sha256" in r]
    assert all([r["question_id"] for r in p] == qids for p in pairs)
    pair_delta = np.array([[r["removed_margin"] - r["sham_margin"] + alpha * (r["removed"] - r["sham"])
                            for r in p] for p in pairs])
    direction = (pair_delta > 0).astype(float) + .5*(pair_delta == 0)
    recovered = (applied["abstained"][:, native] & ~base["abstained"][:, native]).sum(axis=0)
    histogram = dict(Counter(map(int, recovered)))
    return {"protocol": blend["protocol"], "choice_sha256": digest(blend_path), "raw_sha256": hashes, "mode": mode,
            "native_delta_vs_common": contrasts((applied["abstained"].astype(float) - common["abstained"])[:, native], labels[native]),
            "f1_delta_vs_common": contrasts((applied["answer_f1"] - common["answer_f1"])[:, ~native], labels[~native]),
            "native_delta_vs_window": contrasts((applied["abstained"].astype(float) - base["abstained"])[:, native], labels[native]),
            "f1_delta_vs_window": contrasts((applied["answer_f1"] - base["answer_f1"])[:, ~native], labels[~native]),
            "native_additional_per_paper_histogram": histogram,
            "native_zero_recovery_bootstrap_probability": float((histogram.get(0, 0)/len(recovered))**len(recovered)),
            "edit_direction": contrasts(direction, np.array([r["support_depth"] for r in cases if "views_sha256" in r]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "test"))
    for name in ("work", "manifest", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--blend", type=Path)
    args = parser.parse_args()
    value = (lock(args.work, args.manifest, args.fit) if args.action == "lock"
             else replay(args.work, args.manifest, args.primary, args.blend))
    write_json(args.output, value)
