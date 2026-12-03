#!/usr/bin/env python3
"""Generated direct numerical checks, including positive, null, ambiguous and hold."""
import json

import numpy as np

from summary_e697 import DIAGNOSTICS, SEEDS, summarize


def evaluate(target, logits, geometry, diagnostics=DIAGNOSTICS):
    result = summarize(target, logits, geometry, diagnostics)
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


def make():
    families = np.arange(128)
    truth = np.zeros((128, 2, 2), dtype="<i8")
    truth[..., 0] = (families % 64)[:, None]
    truth[:, 0, 1] = families
    truth[:, 1, 1] = (families + 71) % 128
    logits = np.zeros((3, 2, 5, 128, 2, 192), dtype="<f4")
    for world in (0, 1):
        logits[:, :, :, families, world, truth[:, world, 0]] = 1
        for arm, value in enumerate((1, 0.5, 0.70, 0.75, 1)):
            logits[:, :, arm, families, world, 64 + truth[:, world, 1]] = value
    mask = np.ones((3, 128, 2), dtype=bool)
    mask[0, :32, 0] = False
    return truth, logits, mask


def target_write(logits, targets, arm, level, geometry=0):
    families = np.arange(128)
    for world in (0, 1):
        logits[:, geometry, arm, families, world, 64 + targets[:, world, 1]] = level


def main():
    truth, logits, mask = make()
    # The recomputed lift is close everywhere, but changes every view's stored target bit.
    target_write(logits, truth, 4, np.nextafter(np.float32(1), np.float32(2)))
    # The strongest wrong label is not the partner-world label, so the full margin differs.
    unrelated = (int(truth[0, 0, 1]) + 17) % 128
    logits[0, 0, 1, 0, 0, 64 + unrelated] = np.float32(0.5)
    positive = evaluate(truth, logits, mask)
    assert positive["decision"] == "supported"
    assert positive["admission"]["common_label_free_geometry_families"] == 96
    assert list(positive["admission"]["strict_radial_stock_both_world_joint_families"].values()) == [128, 128, 128]
    assert positive["lifted_check"]["radial"]["bitwise_exact_full_logit_views"] == 0
    assert positive["lifted_check"]["dot"]["bitwise_exact_full_logit_views"] == 768
    row = positive["all_native_head_metrics_by_seed"][str(SEEDS[0])]["radial"]["no_energy"]["all_families"]
    assert row["paired_full_payload_strict_families"] == 127
    assert row["paired_full_payload_stable_following_families"] == 128
    assert row["paired_two_world_code_strict_following_families"] == 128
    assert row["payload_top_tie_views"] == 1
    numbers = positive["primary_radial_payload_margin"]
    assert np.isclose(numbers["D1_native_minus_refit"]["common_geometry_effect"]["mean"], 0.30)
    assert np.isclose(numbers["D2_native_minus_sham"]["common_geometry_effect"]["mean"], 0.25)

    no_direction = logits.copy()
    target_write(no_direction, truth, 3, 0.97)
    null = evaluate(truth, no_direction, mask)
    assert null["decision"] == "practical_effect_excluded"
    assert null["primary_radial_payload_margin"]["D1_native_minus_refit"]["scope_status"] == "supported_above_practical_floor"
    assert null["primary_radial_payload_margin"]["D2_native_minus_sham"]["scope_status"] == "practical_floor_excluded"

    heterogeneous = logits.copy()
    target_write(heterogeneous, truth, 3, np.concatenate((np.full(80, 0.80), np.full(48, 1.0))))
    undecided = evaluate(truth, heterogeneous, mask)
    assert undecided["decision"] == "unresolved"
    assert undecided["primary_radial_payload_margin"]["D2_native_minus_sham"]["scope_status"] == "unresolved_at_practical_floor"

    not_competent = logits.copy()
    not_competent[1, 0, 0, :26, 0, 64 + truth[:26, 0, 1]] = -1
    not_competent[1, 0, 4] = not_competent[1, 0, 0]
    held = evaluate(truth, not_competent, mask)
    assert held["decision"] == "hold" and not held["admission"]["stock_gate_passed"]
    assert held["admission"]["strict_radial_stock_both_world_joint_families"][str(SEEDS[1])] == 102

    not_matched = mask.copy()
    not_matched[-1, 32, 1] = False
    held_geom = evaluate(truth, logits, not_matched)
    assert held_geom["decision"] == "hold" and held_geom["admission"]["common_label_free_geometry_families"] == 95
    assert held_geom["admission"]["stock_gate_passed"]

    wrong_lift = logits.copy()
    wrong_lift[1, 0, 4, 18, 1, 100] += 0.001
    assert evaluate(truth, wrong_lift, mask)["reason"] == "lifted_full_logit_tolerance"
    assert evaluate(truth, logits, mask, {**DIAGNOSTICS, "native_noop_bitwise": 1})["reason"] == "unverified_physical_scope"
    assert evaluate(truth, logits[..., :-1], mask)["reason"] == "exact_array_contract"
    incorrect = truth.copy()
    incorrect[1, 1, 1] = 64
    assert evaluate(incorrect, logits, mask)["reason"] == "paired_native_target_contract"
    print(json.dumps({"generated_only": True, "positive_decision": positive["decision"],
                      "practical_exclusion": null["decision"], "ambiguous_decision": undecided["decision"],
                      "geometry_and_stock_holds": 2, "scope_or_shape_negative_controls": 4,
                      "closest_lift_nonbitwise_accepted": True,
                      "strict_tie_and_full_original_candidate_rival_verified": True}, sort_keys=True))


if __name__ == "__main__":
    main()
