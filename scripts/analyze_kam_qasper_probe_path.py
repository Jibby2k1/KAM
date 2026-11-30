#!/usr/bin/env python3
"""Diagnose the native/paired training objective on development papers only."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit

from analyze_kam_qasper_probe_objectives import design, train
from analyze_kam_qasper_sufficiency_controls import auc
from audit_kam_natural_data import stable
from fit_kam_qasper_sufficiency import RIDGE, WINDOW, collect, matrix
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import NATIVE, SEEDS


MIXES = (0., .25, .5, .75, .9, .95, .99, 1.)
PROTOCOL = "kam-qasper-development-probe-objective-path-v1"


def folds(cases):
    native = [r for r in cases if r["cohort"] == NATIVE]
    paired = [r for r in cases if "views_sha256" in r]
    other = [r for r in cases if r["cohort"] != NATIVE and "views_sha256" not in r]
    assert len(native) + len(paired) + len(other) == len(cases)
    assert len({r["paper_id"] for r in cases}) == len(cases)
    strata = [sorted(group,key=lambda r: stable(PROTOCOL+r["paper_id"])) for group in (native,paired,other)]
    return [[r for group in strata for r in group[i::len(native)]] for i in range(len(native))]


def moments(x, weight, theta):
    probabilities = expit(-x @ theta)
    gradient = -(weight*probabilities) @ x
    hessian = x.T @ ((weight*probabilities*(1-probabilities))[:,None] * x)
    return gradient, hessian


def report(work, manifest):
    cases, records, edits, _, _, _, hashes = collect(work, manifest, "train")
    cal, cal_records, _, _, _, _, cal_hash = collect(work, manifest, "calibration")
    panels = folds(cases)
    full = design(cases,records,edits)
    theta, gradients = {}, {}
    for mix in MIXES:
        _, _, weight, native, paired = full
        solution, residual = train(native,paired,weight,mix)
        g_n,h_n = moments(native,weight,solution)
        g_p,h_p = moments(paired,np.full(len(paired),1/len(paired)),solution)
        hessian = (1-mix)*h_n + mix*h_p + RIDGE*np.eye(solution.size)
        contrast = g_p-g_n
        tangent = np.linalg.solve(hessian,-contrast)
        rank = np.linalg.eigvalsh(hessian)
        assert rank[0] >= RIDGE-1e-12
        cosine = (g_n @ g_p)/(np.linalg.norm(g_n)*np.linalg.norm(g_p))
        theta[mix] = solution
        gradients[mix] = {"fit_gradient_l2": residual, "component_cosine": float(cosine),
            "hessian_min_eigenvalue": float(rank[0]), "hessian_max_eigenvalue": float(rank[-1]),
            "path_tangent_l2": float(np.linalg.norm(tangent)), "stationary_lipschitz_bound": float(np.linalg.norm(contrast)/RIDGE)}
        if mix == .5:
            radius = 1e-4
            left, _ = train(native,paired,weight,mix-radius)
            right, _ = train(native,paired,weight,mix+radius)
            central = (right-left)/(2*radius)
            gradients[mix]["central_difference_relative_error"] = float(np.linalg.norm(tangent-central)/np.linalg.norm(tangent))

    groups = {mix: [] for mix in MIXES}
    for test in panels:
        held = {r["question_id"] for r in test}
        train_cases = [r for r in cases if r["question_id"] not in held]
        train_edits = {seed: {k:v for k,v in edit.items() if k not in held} for seed,edit in edits.items()}
        center, scale, weights, native, paired = design(train_cases,records,train_edits)
        present = matrix(test,records,WINDOW,"features")
        targets = np.array([r["cohort"] == NATIVE for r in test])
        differences = np.array([np.subtract(row["removed"],row["sham"])
                       for seed in SEEDS for k,row in edits[seed].items() if k in held])/scale
        assert targets.sum() == 1 and differences.size
        for mix in MIXES:
            solution, _ = train(native,paired,weights,mix)
            delta = differences @ solution[:-1]
            correct = (delta>0) + .5*(delta==0)
            groups[mix].append({"edit_correct": float(correct.sum()),"edit_presentations": int(correct.size),
                "native_auc_by_seed": auc((present-center)/scale @ solution[:-1]+solution[-1],targets)})

    center,scale = full[:2]
    train_features = matrix(cases,records,WINDOW,"features")
    train_native = np.array([r["cohort"] == NATIVE for r in cases])
    cal_features = matrix(cal,cal_records,WINDOW,"features")
    cal_native = np.array([r["cohort"] == NATIVE for r in cal])
    outcomes = {}
    for mix in MIXES:
        lines = groups[mix]
        fitted = theta[mix]
        outcomes[str(mix)] = gradients[mix] | {"folds": lines,
            "cv_edit_direction": sum(x["edit_correct"] for x in lines)/sum(x["edit_presentations"] for x in lines),
            "cv_native_auc": float(np.mean([x["native_auc_by_seed"] for x in lines])),
            "training_native_auc": float(np.mean(auc((train_features-center)/scale @ fitted[:-1]+fitted[-1],train_native))),
            "external_calibration_native_auc": float(np.mean(auc((cal_features-center)/scale @ fitted[:-1]+fitted[-1],cal_native))),
            "full_fit_distance_from_paired_l2": float(np.linalg.norm(fitted-theta[1.]))}
    return {"protocol":PROTOCOL,"raw_sha256":hashes | cal_hash,
            "fold_papers": [[r["paper_id"] for r in group] for group in panels], "objectives": outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work","manifest","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    write_json(args.output,report(args.work,args.manifest))
