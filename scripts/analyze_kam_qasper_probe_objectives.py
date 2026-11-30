#!/usr/bin/env python3
"""Compare the frozen representation's native-only and pair-only objectives on calibration."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from analyze_kam_qasper_sufficiency_controls import auc, fixed_panel_frontier
from audit_kam_natural_data import digest
from fit_kam_qasper_sufficiency import DIMENSIONS, FIELDS, MAX_CAL_LOSS, RIDGE, SEED_CAL_LOSS, WINDOW, collect, matrix
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import NATIVE, SEEDS, read
from summarize_kam_qasper_abstention import best, sweep


def design(cases, records, edits):
    features = matrix(cases, records, WINDOW, "features").reshape(-1, DIMENSIONS)
    native = np.tile([r["cohort"] == NATIVE for r in cases], len(SEEDS))
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), .1)
    standardized = (features-center)/scale
    labels = np.where(native, 1., -1.)
    signed = np.column_stack((standardized, np.ones(len(standardized)))) * labels[:, None]
    differences = np.array([np.subtract(row["removed"], row["sham"])
                            for seed in SEEDS for row in edits[seed].values()]) / scale
    paired = np.column_stack((differences, np.zeros(len(differences))))
    case_weight = np.where(native, .5/native.sum(), .5/(~native).sum())
    return center, scale, case_weight, signed, paired


def train(signed, paired, case_weight, pair_weight):
    design_matrix = np.concatenate((signed, paired))
    weights = np.r_[case_weight*(1-pair_weight), np.full(len(paired), pair_weight/len(paired))]

    def objective(theta):
        logits = design_matrix @ theta
        loss = weights @ np.logaddexp(0, -logits) + .5*RIDGE*(theta @ theta)
        gradient = -(weights*expit(-logits)) @ design_matrix + RIDGE*theta
        return loss, gradient

    result = minimize(objective, np.zeros(DIMENSIONS+1), jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 500})
    residual = float(np.linalg.norm(result.jac))
    assert result.success and residual < 1e-7
    return result.x, residual


def report(work, manifest, fit_path):
    cases, records, edits, _, _, _, train_hashes = collect(work, manifest, "train")
    fit = read(fit_path)
    assert train_hashes == fit["raw_sha256"]
    center, scale, weight, signed, paired = design(cases, records, edits)
    cases, records, _, _, _, _, cal_hashes = collect(work, manifest, "calibration")
    native = np.array([r["cohort"] == NATIVE for r in cases])
    clipped = np.array([r["cropped"] for r in cases])
    features = matrix(cases, records, WINDOW, "features")
    baseline = matrix(cases, records, WINDOW, "abstained")
    f1 = matrix(cases, records, WINDOW, "answer_f1")
    baseline_fields = {key: matrix(cases, records, WINDOW, key) for key in FIELDS}
    outcomes = {}
    for name, mix in (("native-only", 0.), ("joint", .5), ("paired-only", 1.)):
        theta, gradient = train(signed, paired, weight, mix)
        w, b = theta[:-1]/scale, theta[-1]-(theta[:-1]/scale)@center
        if name == "joint":
            np.testing.assert_allclose(w, fit["weights"], rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(b, fit["bias"], rtol=1e-5, atol=1e-7)
        exported_weights, exported_bias = w.astype(np.float32).tolist(), float(np.float32(b))
        score = features @ exported_weights + exported_bias
        pair = paired @ theta
        choice = best(sweep(baseline_fields, score, native), MAX_CAL_LOSS, SEED_CAL_LOSS)
        if choice["threshold"] is not None:
            observed = choice["threshold"]
            lower = score[score < observed]
            choice = choice | {"threshold": float((observed+lower.max())/2 if lower.size else observed-1.),
                               "observed_threshold": observed}
        outcomes[name] = {"objective_pair_weight": mix, "gradient_l2": gradient, "calibration_auc_by_seed": auc(score, native),
                          "calibration_cropped_auc_by_seed": auc(score[:, clipped], native[clipped]),
                          "weights": exported_weights, "bias": exported_bias, "locked_calibration_choice": choice,
                          "training_pair_positive_direction": float(((pair>0)+.5*(pair==0)).mean()),
                          "calibration_frontier": fixed_panel_frontier(score, native, baseline, f1)}
    return {"fit_sha256": digest(fit_path), "raw_sha256": train_hashes | cal_hashes,
            "outcomes": outcomes, "calibration_native_papers": int(native.sum())}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "manifest", "fit", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    write_json(args.output, report(args.work, args.manifest, args.fit))
