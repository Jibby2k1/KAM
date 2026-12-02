"""Source custody and generated arithmetic checks without E290 checkpoints or new tapes."""

import json

import numpy as np
import torch

import run_e290 as e290
from diagnose_e303 import (LEARNED, TEACHER_PRIOR, assessment, calibrate, donor_indices, pair_weights, paired, predict)
from source_e303 import ALPHABET_SIZE, PreviousRoles, authority, bare_row_codes, full_row_codes, new_source


def rejects(call, phrase):
    try:
        call()
    except ValueError as error:
        e290.need(phrase in str(error), "a different guard rejected the fixture")
    else:
        raise ValueError("the expected custody guard did not reject")


def old_input_census(p, known):
    r = p["runtime"]
    roles = [(p["generated_canary_seed"], "generated_fixture", (r["generated_warm_updates"]
                + r["generated_timed_updates"]) * p["batch_episodes"], known["canary_tape"]),
             (p["development_seed"], "validation", p["development_episodes"], known["source_receipt"]["development"])]
    roles += [(seed, "fit", p["fit_updates"] * p["batch_episodes"], known["source_receipt"]["fit_by_seed"][str(seed)])
              for seed in p["paired_seeds"]]
    alphabet = np.zeros(ALPHABET_SIZE, dtype=bool)
    rows = 0
    for seed, role, count, committed in roles:
        x, _, _, observed = e290.source(p, seed, role, count)
        for field in ("x_sha256", "shape", "episodes", "predictions"):
            e290.need(observed[field] == committed[field], "frozen prior visible inputs did not replay")
        alphabet[bare_row_codes(x)] = True
        rows += observed["predictions"]
    e290.need(alphabet.all(), "earlier roles do not exhaust the bare alphabet")
    return {"registered_input_role_commits_replayed": len(roles), "registered_input_rows": rows,
            "bare_input_alphabet_covered": int(alphabet.sum()),
            "cpu_legacy_target_bit_replay_required_only_on_pinned_L4_host": True}


def custody_controls(lock, p):
    source, targets, _, pin = e290.source(p, 303901, "generated_fixture", 2)
    old = PreviousRoles()
    old.admit("frozen-fixture", source, targets, pin, new=False)
    changed, new_targets, _, _ = e290.source(p, 303903, "generated_fixture", 2)
    changed[0, 0] = source[0, 0]
    new_targets[0, 0] = targets[0, 0]
    rejects(lambda: old.admit("row-duplicate", changed, new_targets, e290.info_pin(changed, new_targets), new=True),
            "complete supervised row")
    rejects(lambda: old.admit("episode-duplicate", source, targets + 3, e290.info_pin(source, targets + 3), new=True),
            "episode overlap")
    new_targets[0, 0] += 3
    out = old.admit("allowed-bare-overlap", changed, new_targets, e290.info_pin(changed, new_targets), new=True)
    e290.need(out["complete_row_overlap_with_prior_roles"] == 0 and out["bare_input_rows_repeated_from_prior_roles"] >= 1,
              "exact supervised row identity incorrectly rejects bare reuse")
    naked = np.array([0, 0])
    zero_words = full_row_codes(naked, torch.tensor([+0., -0.]))
    e290.need(len(np.unique(zero_words)) == 2, "full-row identity collapsed distinct FP32 target bits")
    rejects(lambda: new_source(lock, p, old, "assessment"), "requires sealed calibration")
    rejects(lambda: new_source(lock, p, old, "held"), "unregistered diagnostic domain")
    return {"complete_supervised_collision_rejected": True, "episode_collision_independent_of_labels_rejected": True,
            "bare_input_repeat_allowed_and_counted": True, "FP32_target_bits_distinguished": True,
            "assessment_before_calibration_rejected": True, "held_domain_rejected": True}


def synthetic_panel(p, seed):
    _, labels, teacher, _ = e290.source(p, seed, "generated_fixture", 24)
    h = teacher[0].double()
    raw = teacher[1].double()
    y = labels.double()
    panels = {"teacher": [(h, TEACHER_PRIOR)], "raw": [(raw, torch.zeros_like(TEACHER_PRIOR))]}
    rotations = (torch.eye(4, dtype=torch.float64), torch.eye(4, dtype=torch.float64).roll(1, 0))
    static = {}
    for j, name in enumerate(LEARNED):
        R = rotations[j]
        panels[name] = [((h if seed_index != 1 else raw) @ R, R.T @ (TEACHER_PRIOR + seed_index * .02))
                        for seed_index, _ in enumerate(p["paired_seeds"])]
        static[name] = np.stack([e290.score_windows(p, predict(x, y, prior, "inf"), y) for x, prior in panels[name]])
    return panels, static, y


def verify_diagnostic(lock, p):
    cal, static_cal, labels = synthetic_panel(p, 303911)
    selected, matrices, curve = calibrate(lock, p, cal, static_cal, labels)
    e290.need(set(selected) == {"T1", "K4", "teacher", "raw"} and all(
        selected[name] in lock["ridge_grid"] and curve["calibration_curve_late_nmse"][name][selected[name]]["pooled_late_nmse"]
        == min(a["pooled_late_nmse"] for a in curve["calibration_curve_late_nmse"][name].values())
        for name in selected), "calibration grid selection did not replay")
    x, theta = cal["teacher"][0]
    predictions = predict(x, labels, theta, ".25")
    for j in range(p["episode_length"]):
        h = x[0, :j]
        direct = torch.linalg.solve(h.T @ h + .25 * torch.eye(4, dtype=torch.float64),
                                    h.T @ labels[0, :j] + .25 * theta)
        torch.testing.assert_close(x[0, j] @ direct, predictions[0, j], rtol=1e-12, atol=1e-12)
    cut = 6
    edited = labels.clone()
    edited[:, cut:] += 10.
    e290.need(torch.equal(predictions[:, :cut + 1], predict(x, edited, theta, ".25")[:, :cut + 1]),
              "current or future labels changed a prediction")
    edited = labels.clone()
    edited[0] += 5.
    e290.need(torch.equal(predictions[1:], predict(x, edited, theta, ".25")[1:]), "episode reset failed")

    newer, static_new, assess_y = synthetic_panel(p, 303913)
    measured = assessment(lock, p, newer, static_new, assess_y, selected, matrices)
    e290.need(measured["all_intervals_conditional_on_frozen_calibration_choices"]
              and set(measured["absolute_scores"]) == set(selected)
              and len(measured["paired_differences"]) == 36, "diagnostic assessment roster changed")
    indices = donor_indices(len(assess_y))
    e290.need(torch.equal(predict(x, labels, theta, "inf"), predict(x, labels[indices], theta, "inf")),
              "prior-only score used donor labels")
    weights = pair_weights(lock, len(p["paired_seeds"]), len(assess_y))
    delta = -0.2 * e290.normalizer()["value"]
    constant = np.full((len(p["paired_seeds"]), len(assess_y), len(p["window_order"])), delta)
    result = paired(p, weights, constant)["late"]
    e290.need(np.allclose(result["paired_crossed_dyad_and_seed_95_interval"], [-.2, -.2])
              and result["favorable_negative_seeds"] == 5 and result["episode_dyads"] == 12,
              "paired seed and donor-dyad bootstrap arithmetic changed")
    return {"direct_prefix_solve": True, "strict_label_causality": True, "episode_reset": True,
            "fixed_lambda_grid_count": len(lock["ridge_grid"]), "donor_prior_only_invariance": True,
            "orthogonal_co_rotation_invariant": True, "assessment_contrasts": len(measured["paired_differences"]),
            "paired_bootstrap_direct_constant_control": True}


if __name__ == "__main__":
    torch.set_num_threads(1)
    lock, p, known, development = authority()
    print(json.dumps({"study": lock["study"], "generated_only": True, "original_held_roles_opened": False,
                      "registered_assessment_constructed": False, "fitted_models_loaded": False, "passed": True,
                      "input_census": old_input_census(p, known), "source_custody": custody_controls(lock, p),
                      "synthetic_diagnostic": verify_diagnostic(lock, p)}, sort_keys=True, separators=(",", ":")))
