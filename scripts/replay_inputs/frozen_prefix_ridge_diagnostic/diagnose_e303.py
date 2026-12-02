"""Replay closed E290 development, calibrate a frozen readout, and assess once."""

from argparse import ArgumentParser
from hashlib import sha256
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import run_e290 as e290
from adaptive_readout import COEFFICIENT_PRIOR, batch_solve
from evaluate_e290 import reload
from source_e303 import LOCK_PIN, STUDY, authority, authenticated_fits, known_prior, new_source

LEARNED = {"T1": ("T1-adaptive", "T1-static"), "K4": ("K4-adaptive", "K1-static")}
BASES = ("T1", "K4", "teacher", "raw")
TEACHER_PRIOR = torch.tensor(COEFFICIENT_PRIOR, dtype=torch.float64)


def guard(lock, started):
    e290.need(perf_counter() - started <= lock["limits"]["application_seconds"]
              and torch.cuda.max_memory_reserved() <= lock["limits"]["peak_cuda_reserved_bytes"],
              "registered E303 application or allocator limit exceeded")


@torch.no_grad()
def recheck_endpoints(lock, p, rows, development, x, y, started):
    models = {}
    finals = {}
    ages = str(p["fit_updates"])
    for seed, arm in e290.cases(p):
        model = reload(p, seed, arm, rows[seed, arm], "cuda").requires_grad_(False)
        predictions = e290.episodes(p, model, x, y)
        observed = e290.metrics(p, e290.score_windows(p, predictions, y))
        expected = development["per_fit_receipts"][f"{seed}-{arm}"]["development_curve"][ages]
        e290.need(observed == expected and observed == rows[seed, arm]["terminal"]["development_curve"][ages],
                  f"exact original E290 development endpoint replay failed for {seed}/{arm}")
        models[seed, arm] = model
        finals[f"{seed}-{arm}"] = {"metrics": observed, "model_tensor_sha256": e290.weight_pin(model)}
        guard(lock, started)
    return models, finals


@torch.no_grad()
def collect_features(p, models, x, y, teacher, *, checkpoint=None):
    """Return frozen FP32 features widened to FP64 without changing the native batch."""
    panels = {"teacher": [(teacher[0].double(), TEACHER_PRIOR)],
              "raw": [(teacher[1].double(), torch.zeros_like(TEACHER_PRIOR))]}
    independent_static = {}
    x, y = x.cuda(), y.cuda()
    for name, (adaptive, static) in LEARNED.items():
        panels[name] = []
        independent_static[name] = []
        for seed in p["paired_seeds"]:
            frozen = models[seed, adaptive]
            vals = torch.cat([e290.features(frozen, batch).cpu()
                              for batch in x.split(p["batch_episodes"])], dim=0)
            e290.need(vals.shape == (*y.shape, 4) and vals.dtype == torch.float32 and bool(vals.isfinite().all()),
                      "invalid frozen adaptive feature shape or dtype")
            panels[name].append((vals.double(), frozen.prior.detach().cpu().double()))
            scores = e290.episodes(p, models[seed, static], x, y)
            independent_static[name].append(e290.score_windows(p, scores, y))
            if checkpoint is not None:
                checkpoint()
    return panels, {k: np.stack(v) for k, v in independent_static.items()}


def predict(feature, prefix, prior, lam):
    e290.need(feature.shape[:-1] == prefix.shape and feature.dtype == prefix.dtype == prior.dtype == torch.float64
              and prior.shape == feature.shape[-1:], "diagnostic solve requires paired FP64 features and one prior vector")
    if lam == "inf":
        out = (feature * prior).sum(-1)
    else:
        out, info = batch_solve(feature, prefix, prior, float(lam))
        e290.need(not bool(info.ne(0).any()), "nonpositive-definite registered prefix ridge")
    e290.need(bool(torch.isfinite(out).all()), "nonfinite diagnostic prediction")
    return out


def stack_score(p, records, prefix, targets, lam):
    return np.stack([e290.score_windows(p, predict(h, prefix, prior, lam), targets) for h, prior in records])


def scores_by_seed(p, role, values):
    rows = {str(seed): e290.metrics(p, row) for seed, row in zip(p["paired_seeds"], values, strict=True)} if role in LEARNED else {}
    pooled = e290.metrics(p, values.reshape(-1, values.shape[-1]))
    return {"pooled_model_episode_pairs": pooled, "by_seed": rows,
            "distinct_episodes": values.shape[1], "model_seed_count": values.shape[0] if role in LEARNED else None}


def rotate_calibration(feature, target):
    left, singular, right = torch.linalg.svd(feature.flatten(0, 1).T @ target.flatten(0, 1), full_matrices=False)
    return left @ right, singular


def error_moments(feature, goal):
    return float((feature - goal).square().sum(-1).mean())


def alignment_record(rotation, sing, h, target):
    array = np.asarray(rotation, dtype="<f8", order="C")
    identity = torch.eye(rotation.shape[0], dtype=rotation.dtype)
    error = float((rotation.T @ rotation - identity).abs().max())
    return {"orthogonal_rotation_sha256": sha256(array.tobytes()).hexdigest(),
            "orthogonal_max_absolute_error": error, "cross_covariance_singular_values": sing.tolist(),
            "native_feature_vs_teacher_mean_square_length": error_moments(h, target),
            "aligned_feature_vs_teacher_mean_square_length": error_moments(h @ rotation, target)}


def rotation_invariance(h, prior, R, labels, tolerance, lam):
    ordinary = predict(h, labels, prior, lam)
    rotated = predict(h @ R, labels, R.T @ prior, lam)
    error = float((rotated - ordinary).abs().max())
    e290.need(error <= tolerance, "isotropic ridge changed under orthogonal co-rotation")
    return error


def calibrate(lock, p, panel, static, targets):
    targets = targets.double()
    normalizer = e290.normalizer()["value"]
    late_idx = p["window_order"].index("late")
    choices, curves, matrices, alignment = {}, {}, {}, {}
    for name in BASES:
        curves[name] = {}
        for lam in lock["ridge_grid"]:
            errors = stack_score(p, panel[name], targets, targets, lam)
            leaf = {"pooled_late_nmse": float(errors[:, :, late_idx].mean() / normalizer)}
            if name in LEARNED:
                leaf["by_seed_late_nmse"] = {str(seed): float(errors[i, :, late_idx].mean() / normalizer)
                                               for i, seed in enumerate(p["paired_seeds"])}
            curves[name][lam] = leaf
        choices[name] = min(lock["ridge_grid"], key=lambda lam: (curves[name][lam]["pooled_late_nmse"], -float(lam)))
        if name in LEARNED:
            matrices[name], alignment[name] = [], {}
            teacher = panel["teacher"][0][0]
            for seed, (h, learned) in zip(p["paired_seeds"], panel[name], strict=True):
                R, singular = rotate_calibration(h, teacher)
                row = alignment_record(R, singular, h, teacher)
                tol = lock["rotation_replay_tolerance"]
                e290.need(row["orthogonal_max_absolute_error"] <= tol
                          and row["aligned_feature_vs_teacher_mean_square_length"] <=
                              row["native_feature_vs_teacher_mean_square_length"] + tol,
                          "calibration feature alignment certificate differs")
                row["co_rotation_prediction_max_error_at_0.25"] = rotation_invariance(h, learned, R, targets, tol, lock["base_lambda"])
                matrices[name].append(R)
                alignment[name][str(seed)] = row
    return choices, matrices, {"calibration_curve_late_nmse": curves, "calibration_alignment": alignment,
                               "calibration_original_static": {name: scores_by_seed(p, name, static[name]) for name in LEARNED}}


def donor_indices(count):
    e290.need(count >= 2 and count % 2 == 0, "donor dyads need an even episode count")
    index = torch.arange(count)
    donors = (index + count // 2) % count
    e290.need(bool((donors != index).all()) and torch.equal(donors[donors], index), "label donor must be a disjoint dyad")
    return donors


def pair_weights(lock, seed_count, episode_count):
    count = lock["bootstrap"]["draws"]
    rng = np.random.Generator(np.random.PCG64(lock["bootstrap"]["seed"]))
    half = episode_count // 2
    source = rng.integers(seed_count, size=(count, seed_count))
    donor_dyads = rng.integers(half, size=(count, half))
    seed_weights = np.zeros((count, seed_count), dtype=np.float64)
    dyad_weights = np.zeros((count, half), dtype=np.float64)
    np.add.at(seed_weights, (np.arange(count)[:, None], source), 1. / seed_count)
    np.add.at(dyad_weights, (np.arange(count)[:, None], donor_dyads), 1. / half)
    return seed_weights, dyad_weights


def paired(p, weights, differences):
    seeds, episodes, windows = differences.shape
    half = episodes // 2
    seed_weights, dyad_weights = weights
    e290.need(seed_weights.shape[1] == seeds and dyad_weights.shape[1] == half
              and windows == len(p["window_order"]), "paired diagnostic shape differs")
    n = e290.normalizer()["value"]
    dyads = (differences[:, :half] + differences[:, half:]) / (2 * n)
    # Common resampling weights preserve the paired arm and donor structure.
    per_draw_seed = (dyad_weights @ dyads.transpose(1, 0, 2).reshape(half, -1)).reshape(-1, seeds, windows)
    boot = np.einsum("ds,dsw->dw", seed_weights, per_draw_seed)
    endpoints = np.quantile(boot, [.025, .975], axis=0)
    per_seed = dyads.mean(axis=1)
    result = {}
    for i, name in enumerate(p["window_order"]):
        signed = per_seed[:, i]
        result[name] = {"left_minus_right_nmse": float(signed.mean()), "paired_crossed_dyad_and_seed_95_interval": endpoints[:, i].tolist(),
                        "by_seed_nmse_difference": {str(seed): float(val) for seed, val in zip(p["paired_seeds"], signed, strict=True)},
                        "favorable_negative_seeds": int((signed < 0).sum()), "paired_seeds": seeds,
                        "episode_dyads": half, "episodes": episodes}
    return result


def assessment(lock, p, panel, static, y, picked, rotations):
    y = y.double()
    donors = donor_indices(len(y))
    placebo = y[donors]
    nodes, align_report = {}, {}
    normal = lock["base_lambda"]
    for name in BASES:
        records = panel[name]
        lam = picked[name]
        values = {
            "registered_0.25": stack_score(p, records, y, y, normal),
            "calibration_selected": stack_score(p, records, y, y, lam),
            "prior_only_infinite": stack_score(p, records, y, y, "inf"),
            "donor_labels_0.25": stack_score(p, records, placebo, y, normal),
            "donor_labels_selected": stack_score(p, records, placebo, y, lam),
        }
        if lam == "inf":
            e290.need(np.array_equal(values["calibration_selected"], values["donor_labels_selected"]),
                      "infinite ridge should ignore donor labels")
        if name in LEARNED:
            values["original_trained_static"] = static[name]
            matrices = rotations[name]
            teacher = panel["teacher"][0][0]
            aligned = []
            align_report[name] = {}
            for seed, R, (h, prior) in zip(p["paired_seeds"], matrices, records, strict=True):
                aligned.append((h @ R, TEACHER_PRIOR))
                align_report[name][str(seed)] = {
                    "native_feature_vs_teacher_mean_square_length": error_moments(h, teacher),
                    "calibration_aligned_feature_vs_teacher_mean_square_length": error_moments(h @ R, teacher),
                    "co_rotation_unchanged_prediction_max_error_at_0.25": rotation_invariance(
                        h, prior, R, y, lock["rotation_replay_tolerance"], normal),
                }
            values["aligned_teacher_prior_0.25"] = stack_score(p, aligned, y, y, normal)
            values["aligned_teacher_prior_selected"] = stack_score(p, aligned, y, y, lam)
        nodes[name] = values
    weights = pair_weights(lock, len(p["paired_seeds"]), len(y))
    summaries = {name: {mode: scores_by_seed(p, name, values) for mode, values in controls.items()}
                 for name, controls in nodes.items()}
    contrasts = {}

    def add(label, lhs, rhs):
        left, right = (nodes[side[0]][side[1]] for side in (lhs, rhs))
        target = (len(p["paired_seeds"]), *left.shape[1:])
        diff = np.broadcast_to(left, target) - np.broadcast_to(right, target)
        contrasts[label] = {"left": list(lhs), "right": list(rhs), "windows": paired(p, weights, diff)}

    for name in BASES:
        add(name + "_selected_minus_registered", (name, "calibration_selected"), (name, "registered_0.25"))
        add(name + "_selected_minus_same_prior", (name, "calibration_selected"), (name, "prior_only_infinite"))
        add(name + "_registered_minus_same_prior", (name, "registered_0.25"), (name, "prior_only_infinite"))
        add(name + "_registered_genuine_minus_donor", (name, "registered_0.25"), (name, "donor_labels_0.25"))
        add(name + "_selected_genuine_minus_donor", (name, "calibration_selected"), (name, "donor_labels_selected"))
        if name in LEARNED:
            add(name + "_selected_minus_original_trained_static", (name, "calibration_selected"), (name, "original_trained_static"))
            add(name + "_registered_minus_true_feature_registered", (name, "registered_0.25"), ("teacher", "registered_0.25"))
            add(name + "_selected_minus_true_feature_selected", (name, "calibration_selected"), ("teacher", "calibration_selected"))
            add(name + "_selected_minus_raw_selected", (name, "calibration_selected"), ("raw", "calibration_selected"))
            add(name + "_aligned_minus_learned_prior_registered", (name, "aligned_teacher_prior_0.25"), (name, "registered_0.25"))
            add(name + "_aligned_minus_learned_prior_selected", (name, "aligned_teacher_prior_selected"), (name, "calibration_selected"))
    for mode in ("registered_0.25", "calibration_selected", "prior_only_infinite", "original_trained_static"):
        add("K4_minus_T1_" + mode, ("K4", mode), ("T1", mode))
    return {"absolute_scores": summaries, "paired_differences": contrasts, "alignment_sensitivity": align_report,
            "all_intervals_conditional_on_frozen_calibration_choices": True,
            "nonlearned_reference_rows_repeated_only_for_paired_contrast_arithmetic": True}


def run(a):
    lock, p, canary, development = authority()
    e290.need(a.fit_work.resolve() != a.output.resolve() and a.fit_work.is_dir(), "keep the original fit archive and diagnostic output separate")
    runtime = e290.runtime(p, "cuda")
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rows, pins = authenticated_fits(lock, p, development, a.fit_work)
    dev_x, dev_y, _, dev_pin = e290.source(p, p["development_seed"], "validation", p["development_episodes"])
    e290.need(dev_pin == canary["source_receipt"]["development"], "exact native development source changed")
    frozen, final_rows = recheck_endpoints(lock, p, rows, development, dev_x.cuda(), dev_y.cuda(), started)
    replay_pin = e290.seal(a.output / "endpoint-replay.json", {
        "study": STUDY, "lock_sha256": LOCK_PIN, "held_roles_opened": False, "fresh_roles_constructed": False,
        "exact_final_development_endpoints_replayed": len(final_rows), "runtime": runtime,
        "e290_development_sha256": lock["e290_failed_development_sha256"],
        "development_tape": dev_pin, "e290_terminal_pins": pins, "endpoint_aggregates": final_rows})
    previous = known_prior(p, canary)
    guard(lock, started)
    x, y, teacher, pin = new_source(lock, p, previous, "calibration")
    panel, static = collect_features(p, frozen, x, y, teacher, checkpoint=lambda: guard(lock, started))
    selected, rotations, curve = calibrate(lock, p, panel, static, y)
    commit_path = a.output / "calibration-seal.json"
    cal_pin = e290.seal(commit_path, {
        **curve, "study": STUDY, "lock_sha256": LOCK_PIN, "calibration_tape": pin,
        "selected_lambdas": selected, "assessment_constructed": False, "weights_updated": False,
        "endpoint_replay_sha256": replay_pin, "ridge_grid": lock["ridge_grid"]})
    guard(lock, started)
    x, y, teacher, assessment_pin = new_source(lock, p, previous, "assessment", calibration_seal=(commit_path, cal_pin))
    panels, statics = collect_features(p, frozen, x, y, teacher, checkpoint=lambda: guard(lock, started))
    measured = assessment(lock, p, panels, statics, y, selected, rotations)
    guard(lock, started)
    e290.need(all(e290.weight_pin(model) == final_rows[f"{seed}-{arm}"]["model_tensor_sha256"]
                  for (seed, arm), model in frozen.items()), "a frozen final checkpoint changed during diagnostics")
    guard(lock, started)
    record = {
        "study": STUDY, "lock_sha256": LOCK_PIN, "status": "sealed-generated-diagnostic",
        "e290_generated_canary_sha256": lock["e290_l4_canary_sha256"],
        "e290_development_sha256": lock["e290_failed_development_sha256"],
        "e290_competence_preserved": development["competence"], "e290_original_held_roles_opened": False,
        "endpoint_replay_sha256": replay_pin, "calibration_sha256": cal_pin, "assessment_tape": assessment_pin,
        "calibration_fixed_before_assessment": True, "selected_lambdas": selected, "runtime": runtime,
        "parameters_updated": False, "analytic_nMSE_normalizer": e290.normalizer(),
        "generated_source_custody": previous.aggregate(), "result": measured,
        "application_wall_seconds": perf_counter() - started, "peak_cuda_allocator": e290.memory("cuda"),
        "raw_tapes_predictions_alignment_matrices_or_model_tensors_exported": False,
    }
    return e290.seal(a.output / "aggregate.json", record)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fit-work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    try:
        answer = run(args)
    except (ValueError, OSError, RuntimeError, AssertionError, KeyError, AttributeError, TypeError) as error:
        stopped = e290.seal(args.output / "stop.json", {"study": STUDY, "lock_sha256": LOCK_PIN, "status": "stopped",
                            "exception": type(error).__name__, "reason": str(error).split("\n", 1)[0][:350],
                            "assessment_timing_eligible": False, "e290_original_held_roles_opened": False})
        print("E303 stopped", stopped, flush=True)
        raise SystemExit(2) from error
    print("E303 exact aggregate", answer, flush=True)
