"""Generated score/receipt mutations and fixed-seed gate regressions for E363."""
from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reduce_e363 as subject


def dump(path, obj):
    raw = json.dumps(obj, allow_nan=False, sort_keys=True).encode("ascii") + b"\n"
    path.write_bytes(raw)
    return subject.digest(raw)


def late_summary(nmse):
    values = {"episodes": 384, "nmse": nmse}
    return {"scores": {"adapted": {"late": values}, "own_prior_only": {"late": values}},
            "representation": {"teacher_representation_r2": .45,
                               "teacher_coordinate_mean_square_error": [.10, .21, .15, .18]}}


def probes(r2):
    factors = [{"mask": mask, "teacher_block_energy": .5, "learner_walsh_block_energy": .41,
                "matching_coordinate_frobenius": .44, "other_coordinate_frobenius": .01,
                "raw_singular_values": [.06, .07], "calibration_whitened_singular_values": [.1, .3]}
               for mask in (3, 12)]
    surface = {"r2_by_block": {"joint_affine": r2, "raw_identity": [.12, -.23]},
               "total_feature_energy": 1., "assessment_feature_norm_mean": .9,
               "assessment_feature_norm_std": .17, "by_teacher_factor": factors}
    fixed_null = {"r2_by_block": {"joint_affine": [0., 0.]}}
    return {"surfaces": {
        "raw_4": surface, "normalized_4": surface,
        "raw_unmodulated_scalars": fixed_null, "crossed_cue_features": fixed_null,
        "oracle_teacher_features": {"joint_r2": {"raw_identity": 1.},
                                    "r2_by_block": {"joint_affine": [1., 1.]}},
    }}


def make_receipts(home):
    cells = home / "fit"
    cells.mkdir()
    denoms = [[1. + i / 256, 2. + i / 256] for i in range(subject.GROUPS)]
    lock = {"study": subject.E340_STUDY, "lock_sha256": subject.E340_LOCK, "stage_pin": subject.E340_STAGE,
            "old_model_or_held_access": False}
    initial = {str(seed): {arch: subject.digest(f"{seed}/{arch}".encode()) for arch in subject.ARCHES}
               for seed in subject.SEEDS}
    prep = {**lock, "complete_fit_slots": 30, "paired_init_weight_sha256": initial,
            "ordered_assessment_teacher_null_sha256": subject.denominator_hash(denoms)}
    prepared_path = home / "prepared.json"
    prepared_sha = dump(prepared_path, prep)
    parent = {**lock, "prepare_sha256": prepared_sha, "native_source_or_earlier_model_read": False,
              "all_parent_held_roles_remain_closed": True, "all_30_matched_fit_terminals_authenticated": True,
              "all_fit_roles_completed_before_scored_data_opened": True,
              "assessment_pairing_group_count": 192, "causal_episode_count": 384, "bootstrap_draws": 4096,
              "terminal_safe_fit_sha256": {}, "matched_fit_telemetry_aggregate": {}}
    for seed in subject.SEEDS:
        for arch in subject.ARCHES:
            parent_ages = {str(age): {
                "causal_development": late_summary(.5),
                "new_checkpoint": {"tensor_sha256": initial[str(seed)][arch] if age == 0 else
                                   subject.digest(f"{seed}/{arch}/{age}".encode())},
            } for age in subject.AGES}
            for arm in (subject.NATIVE, "balanced", "reversed"):
                route = f"{seed}/{arch}/{arm}"
                parent["terminal_safe_fit_sha256"][route] = subject.digest(route.encode())
                parent["matched_fit_telemetry_aggregate"][route] = {
                    "ages": parent_ages, "new_E337_affine_probe": probes([.14, .19]),
                }
    parent_path = home / "parent.json"
    parent_sha = dump(parent_path, parent)
    peak = {"allocated_bytes": 100, "reserved_bytes": 200}
    canary = {
        "study": subject.GENERATED_STUDY, "protocol_sha256": subject.GENERATED_PROTOCOL, "E340_prepared_input_sha256": prepared_sha,
        "E349_stage_sha256": subject.E349_STAGE, "runtime": subject.RUNTIME, "generated_scope_only": True,
        "all_six_lanes_passed": True, "same_forward_scope_and_native_exact_gradient_fit_controls": True,
        "parent_checkpoint_or_held_access": False, "application_wall_s": 8., "peak": peak,
        "lanes": {f"{arch}/{arm}": {
            "updates": 48, "reasons": {"active": 48}, "active_fraction": 1.,
            "matched_forward_and_prior_checks": 2, "native_exact_adamw_steps": 2 if arm == subject.NATIVE else 0,
            "wall_s": .5, "device_s": .45, "projected_fit_s": 67., "max_applied_aux_norm_error": 1e-12,
        } for arch in subject.ARCHES for arm in subject.GENERATED_ARMS},
    }
    canary_path = home / "canary.json"
    canary_sha = dump(canary_path, canary)
    for cell, (seed, arch, arm) in enumerate(subject.CELLS):
        fold = cells / f"cell-{cell:02d}"
        fold.mkdir()
        r2 = {subject.NATIVE: [.14, .19], subject.BLOCKED: [.62, .64], subject.AMPLIFIED: [.17, .21]}[arm]
        mse = {subject.NATIVE: .5, subject.BLOCKED: .51, subject.AMPLIFIED: .63}[arm]
        rows = {"study": subject.STUDY, "cell": cell, subject.NULL: denoms,
                subject.ERR: [[v * (1 - fit) for v, fit in zip(weights, r2)] for weights in denoms],
                subject.LATE: [mse] * subject.EPISODES}
        score_sha = dump(fold / subject.SCORE_NAME, rows)
        base = parent["matched_fit_telemetry_aggregate"][f"{seed}/{arch}/{subject.NATIVE}"]
        ages = {}
        timing = []
        previous = 0
        for age in subject.AGES:
            ages[str(age)] = {
                "causal_development": late_summary(mse), "causal_wall_s": .31, "causal_event_s": .30,
                "weight_tensor_sha256": base["ages"][str(age)]["new_checkpoint"]["tensor_sha256"],
                "segment_counters": {"active": age - previous} if age else {},
            }
            if age:
                timing.append({"first_update": previous, "last_exclusive": age, "wall_s": 2., "event_s": 1.})
            previous = age
        term = {
            "study": subject.STUDY, "protocol_sha256": subject.PROTOCOL, "status": "complete",
            "cell": cell, "seed": seed, "architecture": arch, "arm": arm, "runtime": subject.RUNTIME,
            "E340_preparation_sha256": prepared_sha, "E340_development_sha256": parent_sha,
            "E360_generated_receipt_sha256": canary_sha, "private_score_sha256": score_sha,
            "fit_updates": subject.UPDATES, "parameters": subject.PARAMETERS[arch],
            "active_update_fraction": 1., "arm_update_decisions": {"active": subject.UPDATES},
            "mean_off_diagonal_output_grad_norm": .23, "mean_parameter_separation_ratio": .24,
            "max_applied_auxiliary_norm_relative_error": 0., "ages": ages,
            "native_control_exact_ages": {str(age): True for age in (subject.AGES if arm == subject.NATIVE else (0,))},
            "distinct_prefix_causal_probe": probes(r2), "fit_timing": timing, "probe_wall_s": 1., "probe_cuda_s": .9,
            "allocator_peak": peak, "application_wall_s": 9., "earlier_checkpoint_weights_or_held_opened": False,
        }
        dump(fold / subject.TERM_NAME, term)
    return cells, prepared_path, prepared_sha, parent_path, parent_sha, canary_path, canary_sha


def gate_fixtures():
    denom = ((1., 1.),) * subject.GROUPS
    c, e = {}, {}
    for i, seed in enumerate(subject.SEEDS):
        e[(seed, subject.BLOCKED)] = ((.4, .41),) * subject.GROUPS
        e[(seed, subject.NATIVE)] = ((.72, .73) if i != 1 else (.3, .31),) * subject.GROUPS
        e[(seed, subject.AMPLIFIED)] = ((.72, .73) if i != 0 else (.3, .31),) * subject.GROUPS
        for arm in subject.ARMS:
            c[(seed, arm)] = (.5,) * subject.EPISODES
    decision = subject.reduce_architecture(e, denom, c, draws=96)
    assert all(v["passes"] for v in decision["decreased_cross_gradient_comparisons"].values())
    assert decision["same_seed_positive_both_and_competent_count"] == 3
    assert not decision["passes_development_only"]
    for seed in subject.SEEDS:
        e[(seed, subject.NATIVE)] = ((.72, .73),) * subject.GROUPS
        e[(seed, subject.AMPLIFIED)] = ((.72, .73),) * subject.GROUPS
        c[(seed, subject.BLOCKED)] = (.525,) * subject.EPISODES
    decision = subject.reduce_architecture(e, denom, c, draws=96)
    assert not decision["causal_late_nmse"]["passes"] and not decision["passes_development_only"]
    for seed in subject.SEEDS:
        c[(seed, subject.BLOCKED)] = (.5,) * subject.EPISODES
        e[(seed, subject.AMPLIFIED)] = ((.43, .46),) * subject.GROUPS
    decision = subject.reduce_architecture(e, denom, c, draws=96)
    assert not decision["decreased_cross_gradient_comparisons"][subject.AMPLIFIED]["passes"]
    assert not decision["passes_development_only"]
    for seed in subject.SEEDS:
        e[(seed, subject.NATIVE)] = ((.4, .41),) * (subject.GROUPS - 1) + ((30., 30.),)
        e[(seed, subject.AMPLIFIED)] = e[(seed, subject.NATIVE)]
    decision = subject.reduce_architecture(e, denom, c, draws=96)
    test = decision["decreased_cross_gradient_comparisons"][subject.NATIVE]
    assert test["decreased_minus_comparator_mean_gain"] > .1 and test["conditional_fixed_seed_paired_interval_95"][0] == 0.
    assert not decision["passes_development_only"]


def rejected(fn, reason):
    try:
        fn()
    except ValueError as problem:
        assert str(problem) == reason, (str(problem), reason)
    else:
        raise AssertionError(f"accepted invalid record for {reason}")


def main():
    gate_fixtures()
    with TemporaryDirectory(prefix="e363-reducer-") as folder:
        home = Path(folder)
        cells, prepared, prep_sha, parent, parent_sha, canary, canary_sha = make_receipts(home)
        stage = Path(subject.__file__).resolve().parent
        manifest = subject.digest((stage / "E363_REDUCER.sha256").read_bytes())
        args = Namespace(cells=cells, prepared=prepared, parent_development=parent, canary=canary,
                         canary_sha256=canary_sha, reducer_manifest_sha256=manifest)
        with patch.multiple(subject, E340_PREPARED=prep_sha, E340_DEVELOPMENT=parent_sha):
            result = subject.run(args)
            assert result["both_architectures_pass_development_only"]
            assert result["all_30_terminals_authenticated_before_private_scores_opened"]
            assert len(result["matched_fit_telemetry_aggregate"]) == 30
            assert result["bootstrap"]["assessment_seed"] == 363103 and result["bootstrap"]["causal_seed"] == 363107
            assert result["confirmatory_role_generated"] is False
            encoded = json.dumps(result, allow_nan=False)
            assert all(key not in encoded for key in (subject.ERR, subject.NULL, subject.LATE, subject.SCORE_NAME))
            prep, earlier, canary_receipt = subject.frozen_inputs(prepared, parent, canary, canary_sha)
            base_validate = lambda: subject.validate_package(cells, prep, earlier, canary_sha)
            base_reduce = lambda: subject.reduce_package(base_validate(), prep)

            extra = cells / "cell-30"
            extra.mkdir()
            rejected(base_validate, "complete_exact_30_cell_directory_required")
            extra.rmdir()
            last = cells / "cell-29" / subject.TERM_NAME
            original = last.read_bytes()
            term = json.loads(original)
            modified = {**term, "seed": 340031}
            dump(last, modified)
            original_read = subject.read_json
            reads = []

            def audit(path, **kwargs):
                reads.append(path.name)
                return original_read(path, **kwargs)

            with patch.object(subject, "read_json", audit):
                rejected(base_validate, "unmatched_terminal_cell_scope_or_parent")
            assert reads == [subject.TERM_NAME] * 30
            dump(last, {**term, "E340_preparation_sha256": "0" * 64})
            rejected(base_validate, "unmatched_terminal_cell_scope_or_parent")
            dump(last, {**term, "arm": subject.NATIVE})
            rejected(base_validate, "unmatched_terminal_cell_scope_or_parent")
            dump(last, {**term, "fit_updates": True})
            rejected(base_validate, "unmatched_terminal_cell_scope_or_parent")
            dump(last, {**term, "active_update_fraction": .5})
            rejected(base_validate, "invalid_update_engagement_or_geometry")
            bad = deepcopy(term)
            bad["native_control_exact_ages"]["0"] = 1
            dump(last, bad)
            rejected(base_validate, "terminal_checkpoint_parity_scope_changed")
            last.write_bytes(original)

            score = cells / "cell-29" / subject.SCORE_NAME
            saved = score.read_bytes()
            score.write_bytes(saved + b" \n")
            rejected(base_reduce, "input_sha256_changed")
            raw = json.loads(saved)
            raw[subject.NULL].reverse()
            seal = dump(score, raw)
            dump(last, {**term, "private_score_sha256": seal})
            rejected(base_reduce, "private_teacher_null_changed_or_reordered")
            raw = json.loads(saved)
            raw[subject.ERR][0][1] = 1.e6
            seal = dump(score, raw)
            dump(last, {**term, "private_score_sha256": seal})
            rejected(base_reduce, "private_score_does_not_recreate_terminal_aggregate")
            raw = saved.replace(b'"cell": 29', b'"cell": 29, "cell": 29')
            score.write_bytes(raw)
            dump(last, {**term, "private_score_sha256": subject.digest(raw)})
            rejected(base_reduce, "duplicate_json_object_field")
            raw = saved.replace(b'"cell": 29', b'"cell": NaN')
            score.write_bytes(raw)
            dump(last, {**term, "private_score_sha256": subject.digest(raw)})
            rejected(base_reduce, "invalid_or_nonfinite_input_json")
            score.write_bytes(saved)
            last.write_bytes(original)

            bad_canary = deepcopy(canary_receipt)
            bad_canary["lanes"][f"{subject.ARCHES[0]}/{subject.GENERATED_ARMS[1]}"]["projected_fit_s"] = 401.
            rejected(lambda: subject.validate_canary(bad_canary), "E363_canary_engagement_timing_or_exactness_failed")
            rejected(lambda: subject.frozen_inputs(prepared, parent, canary, "f" * 64), "input_sha256_changed")
    print("Matched 30-cell production-size generated replay passed; 4 separate gate cases and 14 fail-closed mutations passed.")


if __name__ == "__main__":
    main()
