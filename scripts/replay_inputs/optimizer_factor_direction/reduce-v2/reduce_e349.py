"""Authenticate and aggregate the fixed E349 replay without row or vector exports."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import fsum, isfinite
import os
from pathlib import Path
import re

from alignment_e349 import FIELDS, RESOLUTION, SAMPLES, SMALL_NORM, STATES, SURFACES


STUDY = "kam-e349-actual-adamw-factor-direction-v1"
PARENT_STUDY = "kam-e340-factor-gradient-redistribution-v1"
PARENT_LOCK = "eef45eba3bbff60d758928b7a5d4a9bd514289d5f1b965955fe63fb98b5ee911"
PARENT_READINESS = "7bac4e01be46203c18af3c15ab47b85464417f2fedad9c63703f734a825d2b6c"
PARENT_STAGE = "042f12d1ddd12b877acdf62ca8840d3852868eb52871767ed83b1a3300832e35"
PARENT_PREPARE = "9413bd0ed46ccdcbb7fd260f8879e4f05155a7262c043b9a45330b8a87506be8"
PROTOCOL_SHA = "2b48cfc622051f87fb5b8a1fb6f99e3c562ea4537002968f43fbd738be159edf"
CANARY_STEPS = (0, 2, 4, 8, 12, 22, 36, 59)
SEEDS = (340031, 340047, 340059, 340063, 340087)
ARCHITECTURES = ("K4-adaptive", "T1-adaptive")
ARMS = ("native_teacher", "balanced", "reversed")
CELLS = tuple((seed, arch, arm) for seed in SEEDS for arch in ARCHITECTURES for arm in ARMS)
CHECKPOINT_AGES = ("0", "256", "768", "1536")
PARENT_OBSERVATIONS = (0, 255, 767, 1535)
HYPOTHETICAL = ("native", "balanced", "reversed")
DECISIONS = ("active", "small_or_zero_norm", "near_cancellation", "scale_outside_bounds",
             "unengaged_symmetric_direction")
JOINT_STATES = ("both-downhill", "other", "undefined")
MAX_WALL_S = 480
MAX_RESERVED_BYTES = 4_294_967_296
HEX = re.compile(r"[0-9a-f]{64}")
TERMINAL_FIELDS = (
    "study", "protocol_sha256", "parent_development_sha256", "parent_terminal_sha256",
    "parent_prepare_sha256", "parent_stage_sha256", "cell", "seed", "architecture", "arm",
    "status", "samples", "checkpoint_tensor_sha256", "parent_four_stage_bit_parity",
    "fit_updates", "timings", "opened_parent_weight_or_held_files",
)
SAMPLE_FIELDS = ("step", "decision_reason", "applied_policy_weights",
                 "same_state_auxiliary_factor_cosines", "selected_parent_observation_exact",
                 "measurement")
MEASURE_FIELDS = (
    "directions", "factor_gradient_cosine", "normalized_factor_alignment_to_scalar",
    "factor_norms", "native_auxiliary_norm", "analytic_applied_auxiliary_factor_cosines",
    "analytic_applied_matches_measured_sign", "equal_effective_length_counterfactual_cosines",
    "applied_minus_analytical_L2", "combined_minus_component_L2", "combined_L2_cap",
    "native_minus_component_L2",
)


def require(condition, name):
    if not condition:
        raise ValueError(name)


def has_exact(value, keys):
    return type(value) is dict and set(value) == set(keys)


def is_hash(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def number(value, lo=None, hi=None):
    return (type(value) in (int, float) and isfinite(value)
            and (lo is None or lo <= value) and (hi is None or value <= hi))


def exact_int(value, expected):
    return type(value) is int and value == expected


def finite_pair(values, predicate):
    return type(values) is list and len(values) == 2 and all(predicate(v) for v in values)


def cosine(value):
    return value is None or number(value, -1, 1)


def no_duplicate_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def no_json_constant(_value):
    raise ValueError("nonfinite_input_json")


def checked_json(path, expected=None):
    require(path.is_file() and not path.is_symlink(), "missing_or_linked_input_file")
    payload = path.read_bytes()
    pin = sha256(payload).hexdigest()
    require(expected is None or (is_hash(expected) and pin == expected), "input_sha256_changed")
    data = json.loads(payload, object_pairs_hook=no_duplicate_pairs, parse_constant=no_json_constant)
    require(type(data) is dict, "expected_object_receipt")
    return data, pin


def name_for(cell):
    return "/".join(map(str, cell))


def validate_parent(parent):
    require(parent.get("study") == PARENT_STUDY and parent.get("lock_sha256") == PARENT_LOCK
            and parent.get("readiness_sha256") == PARENT_READINESS
            and parent.get("prepare_sha256") == PARENT_PREPARE and parent.get("stage_pin") == PARENT_STAGE
            and parent.get("all_30_matched_fit_terminals_authenticated") is True
            and parent.get("all_fit_roles_completed_before_scored_data_opened") is True
            and parent.get("all_parent_held_roles_remain_closed") is True
            and parent.get("native_source_or_earlier_model_read") is False,
            "unauthenticated_E340_parent")
    names = tuple(map(name_for, CELLS))
    terminals = parent.get("terminal_safe_fit_sha256")
    fits = parent.get("matched_fit_telemetry_aggregate")
    require(has_exact(terminals, names) and all(map(is_hash, terminals.values()))
            and len(set(terminals.values())) == len(names) and has_exact(fits, names),
            "E340_parent_roster_or_commitment_changed")
    for name in names:
        fit = fits[name]
        require(type(fit) is dict and exact_int(fit.get("actual_optimizer_updates"), 1536)
                and exact_int(fit.get("scalar_response_exposure"), 1536 * 12 * 24)
                and has_exact(fit.get("ages"), CHECKPOINT_AGES)
                and has_exact(fit.get("actual_selected_composite_gradient_and_AdamW_update"),
                              map(str, PARENT_OBSERVATIONS))
                and all(is_hash(fit["ages"][age]["new_checkpoint"]["tensor_sha256"])
                        for age in CHECKPOINT_AGES),
                "E340_parent_checkpoint_or_selected_observation_scope_changed")


def outcome(signs):
    if "undefined" in signs:
        return "undefined"
    return "both-downhill" if signs == ("downhill", "downhill") else "other"


def sign(value):
    if value is None:
        return "undefined"
    if abs(value) <= RESOLUTION:
        return "near-zero"
    return "downhill" if value > 0 else "uphill"


def checked_signs(cosines):
    require(finite_pair(cosines, cosine), "invalid_pair_of_factor_cosines")
    return tuple(map(sign, cosines))


def validate_measurement(m):
    require(has_exact(m, MEASURE_FIELDS) and has_exact(m["directions"], SURFACES)
            and finite_pair(m["factor_norms"], lambda x: number(x, 0))
            and cosine(m["factor_gradient_cosine"])
            and finite_pair(m["normalized_factor_alignment_to_scalar"], cosine),
            "invalid_measurement_shape_or_finiteness")
    a, b = m["factor_norms"]
    require((m["factor_gradient_cosine"] is None) == (min(a, b) <= SMALL_NORM),
            "factor_to_factor_cosine_undefined_state_changed")
    for key in ("native_auxiliary_norm", "applied_minus_analytical_L2",
                "combined_minus_component_L2", "combined_L2_cap", "native_minus_component_L2"):
        require(number(m[key], 0), "invalid_L2_measurement")
    require(m["combined_L2_cap"] >= 1e-7
            and m["combined_minus_component_L2"] <= m["combined_L2_cap"],
            "composite_composition_audit_failed")
    measurement = {}
    for surface in SURFACES:
        direction = m["directions"][surface]
        require(has_exact(direction, ("rate_direction_norm", "cosines", "factor_signs"))
                and number(direction["rate_direction_norm"], 0)
                and has_exact(direction["cosines"], FIELDS)
                and all(map(cosine, direction["cosines"].values())),
                "invalid_surface_norm_or_cosine")
        cosines = tuple(direction["cosines"][f] for f in FIELDS)
        values = tuple(map(sign, cosines[:2]))
        require(direction["factor_signs"] == list(values), "surface_factor_sign_mismatch")
        require(all((c is None) == (min(rate_norm, direction["rate_direction_norm"]) <= SMALL_NORM)
                    for c, rate_norm in zip(cosines[:2], (a, b), strict=True))
                and (direction["rate_direction_norm"] > SMALL_NORM or cosines[2] is None),
                "surface_cosine_undefined_state_changed")
        measurement[surface] = {"factors": values, "scalar_task": sign(cosines[2]), "cosines": cosines}

    applied = checked_signs(m["analytic_applied_auxiliary_factor_cosines"])
    equal = checked_signs(m["equal_effective_length_counterfactual_cosines"])
    observed = measurement["auxiliary"]["factors"]
    comparison = m["analytic_applied_matches_measured_sign"]
    expected = [x == y for x, y in zip(applied, observed, strict=True)]
    require(finite_pair(comparison, lambda x: type(x) is bool) and comparison == expected,
            "analytic_applied_sign_accounting_changed")
    return measurement, applied, equal


def validate_cell(row, ix, parent, parent_pin, protocol_pin):
    key = CELLS[ix]
    seed, arch, arm = key
    name = name_for(key)
    fit = parent["matched_fit_telemetry_aggregate"][name]
    require(has_exact(row, TERMINAL_FIELDS) and row["study"] == STUDY
            and row["status"] == "complete" and row["protocol_sha256"] == protocol_pin
            and row["parent_development_sha256"] == parent_pin
            and row["parent_terminal_sha256"] == parent["terminal_safe_fit_sha256"][name]
            and row["parent_prepare_sha256"] == parent["prepare_sha256"]
            and row["parent_stage_sha256"] == parent["stage_pin"]
            and exact_int(row["cell"], ix) and exact_int(row["seed"], seed)
            and (row["architecture"], row["arm"]) == (arch, arm)
            and row["parent_four_stage_bit_parity"] is True
            and row["opened_parent_weight_or_held_files"] is False
            and exact_int(row["fit_updates"], 1536)
            and has_exact(row["checkpoint_tensor_sha256"], CHECKPOINT_AGES)
            and all(row["checkpoint_tensor_sha256"][age]
                    == fit["ages"][age]["new_checkpoint"]["tensor_sha256"] for age in CHECKPOINT_AGES),
            "E349_terminal_parent_parity_or_scope_changed")
    t = row["timings"]
    require(has_exact(t, ("application_wall_s", "peak_allocated_bytes", "peak_reserved_bytes"))
            and number(t["application_wall_s"], 0, MAX_WALL_S) and t["application_wall_s"] > 0
            and all(type(t[k]) is int for k in ("peak_allocated_bytes", "peak_reserved_bytes"))
            and 0 < t["peak_allocated_bytes"] <= t["peak_reserved_bytes"] <= MAX_RESERVED_BYTES,
            "E349_application_time_or_memory_gate_failed")
    require(type(row["samples"]) is list and len(row["samples"]) == len(SAMPLES),
            "E349_sample_count_changed")
    results = {}
    for step, sample in zip(SAMPLES, row["samples"], strict=True):
        require(has_exact(sample, SAMPLE_FIELDS) and exact_int(sample["step"], step)
                and sample["decision_reason"] in DECISIONS
                and sample["selected_parent_observation_exact"] is (True if step in PARENT_OBSERVATIONS else None)
                and has_exact(sample["same_state_auxiliary_factor_cosines"], HYPOTHETICAL),
                "E349_sample_ordinal_or_parent_observation_changed")
        decision = sample["decision_reason"]
        weights = sample["applied_policy_weights"]
        active = decision == "active" and arm != "native_teacher"
        require(finite_pair(weights, lambda w: number(w) and w > 0) if active else weights is None,
                "E349_sample_policy_weights_changed")
        hypothetical_cosines = sample["same_state_auxiliary_factor_cosines"]
        hypothetical = {n: checked_signs(hypothetical_cosines[n]) for n in HYPOTHETICAL}
        if decision != "active":
            require(hypothetical["native"] == hypothetical["balanced"] == hypothetical["reversed"],
                    "E349_fallback_hypothetical_signs_changed")
        m = sample["measurement"]
        surfaces, analytic, equal = validate_measurement(m)
        factor = m["factor_gradient_cosine"]
        scalar = checked_signs(m["normalized_factor_alignment_to_scalar"])
        applicable = "native" if arm == "native_teacher" else arm
        results[step] = {
            "surfaces": surfaces, "hypothetical": {**hypothetical, "equal_effective_lengths": equal},
            "decision": decision, "applied_analytic": analytic, "hypothetical_applied": hypothetical[applicable],
            "factor_cosine": factor, "scalar": scalar,
            "scalar_cosines": m["normalized_factor_alignment_to_scalar"],
            "hypothetical_cosines": {
                **hypothetical_cosines,
                "equal_effective_lengths": m["equal_effective_length_counterfactual_cosines"],
            },
        }
    return results


def validate_canary(canary, parent, protocol_pin):
    require(canary.get("study") == STUDY and canary.get("protocol_sha256") == protocol_pin
            and canary.get("parent_stage_sha256") == parent["stage_pin"]
            and canary.get("parent_prepare_sha256") == parent["prepare_sha256"]
            and all(canary.get(k) is True for k in
                    ("generated_only", "all_six_lanes_bit_identical",
                     "no_parent_weight_or_held_files_opened", "passed"))
            and exact_int(canary.get("verified_lanes"), 6)
            and has_exact(canary.get("lanes"), (f"{a}/{t}" for a in ARCHITECTURES for t in ARMS)),
            "E349_unqualified_or_mismatched_physical_canary")
    runtime = canary.get("runtime")
    expected = {"cuda": "12.8", "device": "cuda", "gpu": "NVIDIA L4", "torch": "2.8.0+cu128",
                "precision": "deterministic FP32 TF32 off", "sdpa_flash_enabled": True,
                "optimizer_graph_captured": False}
    require(type(runtime) is dict and all(runtime.get(k) == v for k, v in expected.items())
            and runtime.get("sdpa_flash_enabled") is True
            and runtime.get("optimizer_graph_captured") is False,
            "E349_physical_runtime_differs_from_E340")
    sources = []
    for lane in canary["lanes"].values():
        require(type(lane) is dict and exact_int(lane.get("optimizer_updates"), 60)
                and lane.get("audited_steps") == list(CANARY_STEPS)
                and lane.get("model_optimizer_gradient_bits_equal") is True
                and all(number(lane.get(k), 0, 180) and lane[k] > 0
                        for k in ("observer_wall_s", "control_wall_s"))
                and number(lane.get("conservative_projected_s"), 0)
                and 0 < lane["conservative_projected_s"] < 400
                and is_hash(lane.get("generated_tape_sha256")),
                "E349_physical_lane_scope_or_budget_changed")
        sources.append(lane["generated_tape_sha256"])
    memory = canary.get("allocator_peak")
    require(len(set(sources)) == 1
            and has_exact(memory, ("allocated_bytes", "reserved_bytes"))
            and all(type(v) is int for v in memory.values())
            and 0 < memory["allocated_bytes"] <= memory["reserved_bytes"] <= MAX_RESERVED_BYTES
            and number(canary.get("application_wall_s"), 0)
            and 0 < canary["application_wall_s"] < MAX_WALL_S,
            "E349_physical_generated_tape_or_global_budget_changed")


def count_states(values, states):
    counts = Counter(values)
    require(set(counts) <= set(states), "unexpected_direction_state")
    return {s: counts[s] for s in states}


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def joint_counts(sign_pairs):
    counts = count_states(map(outcome, sign_pairs), JOINT_STATES)
    total = sum(counts.values())
    defined = total - counts["undefined"]
    return {"scheduled": total, "defined": defined, "joint_downhill": counts["both-downhill"],
            "other": counts["other"], "undefined": counts["undefined"],
            "complete_denominator_joint_downhill_fraction":
                fraction(counts["both-downhill"], total) if defined == total else None}


def state_table(tuples, states):
    counts = Counter(tuples)
    require(all(x in states and y in states for x, y in counts), "unexpected_transition_state")
    return {a: {b: counts[a, b] for b in states} for a in states}


def factor_sign_counts(rows):
    return {f"factor_{i}": count_states((p[i] for p in rows), STATES) for i in range(2)}


def summarize_scalar(values):
    values = list(values)
    defined = [v for v in values if v is not None]
    return {
        "defined": len(defined), "undefined": len(values) - len(defined),
        "mean_over_defined": fsum(defined) / len(defined) if defined else None,
        "minimum": min(defined) if defined else None, "maximum": max(defined) if defined else None,
    }


def aggregate_surfaces(rows):
    result = {}
    for surface in SURFACES:
        records = [r["surfaces"][surface] for r in rows]
        pairs = [r["factors"] for r in records]
        result[surface] = {
            "joint": joint_counts(pairs),
            "factor_direction_sign_counts": factor_sign_counts(pairs),
            "scalar_task_direction_sign_counts": count_states((r["scalar_task"] for r in records), STATES),
            "cosines": {field: summarize_scalar(r["cosines"][i] for r in records)
                        for i, field in enumerate(FIELDS)},
        }
    return result


def agreement_summary(rows, field):
    result = {}
    for i in range(2):
        tuples = [(r[field][i], r["surfaces"]["auxiliary"]["factors"][i]) for r in rows]
        mismatches = [(a, b) for a, b in tuples if a != b]
        result[f"factor_{i}"] = {
            "sign_confusion_counterfactual_to_measured": state_table(tuples, STATES),
            "exact_sign_agreement": len(tuples) - len(mismatches),
            "sign_mismatches": len(mismatches),
            "near_zero_involved_in_mismatch": sum("near-zero" in p for p in mismatches),
            "undefined_involved_in_mismatch": sum("undefined" in p for p in mismatches),
            "strict_opposite_sign_mismatches": sum(set(p) == {"downhill", "uphill"} for p in mismatches),
        }
    return result


def transitions(rows):
    result = {}
    for i, before in enumerate(SURFACES):
        for after in SURFACES[i + 1:]:
            pairs = ((outcome(row["surfaces"][before]["factors"]),
                      outcome(row["surfaces"][after]["factors"])) for row in rows)
            result[f"{before}_to_{after}"] = state_table(pairs, JOINT_STATES)
    return result


def group_summary(rows):
    count = len(rows)
    factor_angles = [r["factor_cosine"] for r in rows if r["factor_cosine"] is not None]
    negative = sum(c < 0 for c in factor_angles)
    pieces = ("native", "balanced", "reversed", "equal_effective_lengths")
    return {
        "sampled_states": count,
        "surfaces": aggregate_surfaces(rows),
        "surface_joint_transitions": transitions(rows),
        "E340_gate_reason_counts": count_states((r["decision"] for r in rows), DECISIONS),
        "factor_gradient_interference": {
            "defined": len(factor_angles), "undefined": count - len(factor_angles),
            "negative_cosine_count": negative,
            "complete_denominator_negative_cosine_fraction": fraction(negative, count)
                if len(factor_angles) == count else None,
            "negative_beyond_resolution_count": sum(c < -RESOLUTION for c in factor_angles),
            "cosine": summarize_scalar(r["factor_cosine"] for r in rows),
        },
        "isolated_scalar_gradient_sign_counts": factor_sign_counts([r["scalar"] for r in rows]),
        "isolated_scalar_gradient_factor_cosines": {
            field: summarize_scalar(r["scalar_cosines"][i] for r in rows)
            for i, field in enumerate(FIELDS[:2])
        },
        "same_state_hypothetical_auxiliary": {
            condition: {
                "all_states": joint_counts([r["hypothetical"][condition] for r in rows]),
                "active_gate_states": joint_counts([r["hypothetical"][condition] for r in rows
                                                   if r["decision"] == "active"]),
                "factor_direction_sign_counts":
                    factor_sign_counts([r["hypothetical"][condition] for r in rows]),
                "factor_cosines": {
                    field: summarize_scalar(r["hypothetical_cosines"][condition][i] for r in rows)
                    for i, field in enumerate(FIELDS[:2])
                },
            } for condition in pieces
        },
        "analytic_applied_vs_measured_auxiliary": agreement_summary(rows, "applied_analytic"),
        "same_state_policy_arm_vs_measured_auxiliary": agreement_summary(rows, "hypothetical_applied"),
    }


def joined_rows(by_cell, archs, arm, seeds=SEEDS, updates=SAMPLES):
    return [by_cell[seed, arch, arm][u] for arch in archs for seed in seeds for u in updates]


def paired_summary(by_cell, archs, control, seeds=SEEDS, updates=SAMPLES):
    times = [(seed, arch, u) for arch in archs for seed in seeds for u in updates]
    fit_deltas = []
    for seed, arch, u in times:
        left, right = (
            outcome(by_cell[seed, arch, arm][u]["surfaces"]["actual_AdamW_step"]["factors"])
            for arm in ("balanced", control)
        )
        fit_deltas.append((left, right))
    defined = [p for p in fit_deltas if "undefined" not in p]
    wins = sum(a == "both-downhill" and b == "other" for a, b in defined)
    losses = sum(a == "other" and b == "both-downhill" for a, b in defined)
    return {
        "scheduled_pairs": len(times), "defined_pairs": len(defined),
        "undefined_pairs": len(times) - len(defined),
        "balanced_only_joint_downhill": wins, "control_only_joint_downhill": losses,
        "same_defined_joint_status": len(defined) - wins - losses,
        "complete_denominator_balanced_minus_control_joint_downhill_fraction":
            fraction(wins - losses, len(times)) if len(defined) == len(times) else None,
        "balanced_by_control_joint_status": state_table(fit_deltas, JOINT_STATES),
    }


def comparisons(by_cell, archs, seeds=SEEDS, updates=SAMPLES):
    return {f"balanced_minus_{control}": paired_summary(by_cell, archs, control, seeds, updates)
            for control in ("native_teacher", "reversed")}


def aggregate(by_cell, timing):
    by_arch = {}
    for arch in ARCHITECTURES:
        by_arch[arch] = {
            "arms": {a: group_summary(joined_rows(by_cell, (arch,), a)) for a in ARMS},
            "actual_AdamW_paired_contrasts": comparisons(by_cell, (arch,)),
            "actual_AdamW_paired_contrasts_by_seed": {
                str(seed): comparisons(by_cell, (arch,), (seed,))
                for seed in SEEDS
            },
            "progression_by_zero_based_update": {
                str(u): {
                    "arms": {a: aggregate_surfaces(joined_rows(by_cell, (arch,), a, updates=(u,)))
                             for a in ARMS},
                    "actual_AdamW_paired_contrasts": comparisons(by_cell, (arch,), updates=(u,)),
                } for u in SAMPLES
            },
        }
    return {
        "sampled_fit_states": len(CELLS) * len(SAMPLES),
        "fits": len(CELLS), "fit_seeds_per_architecture": len(SEEDS),
        "parameter_replay_completed_all_cells": True,
        "per_fit_repeated_zero_based_updates": list(SAMPLES),
        "cosine_resolution": RESOLUTION, "undefined_norm_threshold": SMALL_NORM,
        "sampling_scope": "descriptive, eight repeated updates in each of five fits per architecture and arm",
        "counterfactual_scope": "same-state auxiliary policy directions; native fallback on rejected states; no optimizer trajectory",
        "by_architecture": by_arch,
        "actual_AdamW_paired_contrasts_across_architectures_descriptive":
            comparisons(by_cell, ARCHITECTURES),
        "operational_wall_and_allocator": {
            "application_wall_s_sum": sum(r["application_wall_s"] for r in timing),
            "application_wall_s_max": max(r["application_wall_s"] for r in timing),
            "peak_allocated_bytes_max": max(r["peak_allocated_bytes"] for r in timing),
            "peak_reserved_bytes_max": max(r["peak_reserved_bytes"] for r in timing),
        },
    }


def reduce_from_paths(cells, parent_path, parent_pin, canary_path, canary_pin, *, protocol_path=None):
    protocol = protocol_path or Path(__file__).with_name("PROSPECTIVE_E349.md")
    require(protocol.is_file() and not protocol.is_symlink(), "missing_E349_protocol")
    protocol_pin = sha256(protocol.read_bytes()).hexdigest()
    require(protocol_pin == PROTOCOL_SHA, "E349_protocol_sha256_changed")
    require(is_hash(parent_pin) and is_hash(canary_pin), "E349_requires_both_exact_input_pins")
    parent, _ = checked_json(parent_path, parent_pin)
    validate_parent(parent)
    canary, _ = checked_json(canary_path, canary_pin)
    validate_canary(canary, parent, protocol_pin)

    names = tuple(f"cell-{i:02d}.safe.json" for i in range(len(CELLS)))
    require(cells.is_dir() and not cells.is_symlink()
            and {p.name for p in cells.glob("cell-*")} == set(names),
            "E349_requires_exact_30_complete_terminal_names")
    by_cell, terminal_pins, timing = {}, {}, []
    for ix, (key, name) in enumerate(zip(CELLS, names, strict=True)):
        row, digest = checked_json(cells / name)
        by_cell[key] = validate_cell(row, ix, parent, parent_pin, protocol_pin)
        terminal_pins[name_for(key)] = digest
        timing.append(row["timings"])

    return {
        "study": STUDY, "protocol_sha256": protocol_pin,
        "parent_development_sha256": parent_pin, "physical_canary_sha256": canary_pin,
        "parent_prepare_sha256": parent["prepare_sha256"], "parent_stage_sha256": parent["stage_pin"],
        "verified_parent_terminal_sha256": parent["terminal_safe_fit_sha256"],
        "replay_terminal_sha256": terminal_pins,
        "opened_parent_weight_or_held_files": False,
        "aggregate_only": True,
        **aggregate(by_cell, timing),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--parent-development", type=Path, required=True)
    parser.add_argument("--parent-development-sha256", required=True)
    parser.add_argument("--canary", type=Path, required=True)
    parser.add_argument("--canary-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = reduce_from_paths(args.cells, args.parent_development, args.parent_development_sha256,
                               args.canary, args.canary_sha256)
    with args.output.open("xb") as output:
        os.fchmod(output.fileno(), 0o600)
        output.write((json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        output.flush()
        os.fsync(output.fileno())


if __name__ == "__main__":
    main()
