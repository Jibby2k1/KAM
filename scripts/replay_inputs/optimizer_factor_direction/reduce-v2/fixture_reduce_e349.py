"""Generated-only end-to-end tests for E349 custody and aggregation."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import numpy as np

from alignment_e349 import RESOLUTION, align
from reduce_e349 import (
    ARMS, ARCHITECTURES, CANARY_STEPS, CELLS, CHECKPOINT_AGES, PARENT_LOCK, PARENT_OBSERVATIONS,
    PARENT_PREPARE, PARENT_READINESS, PARENT_STAGE, PARENT_STUDY, SAMPLES, SEEDS, STUDY,
    name_for, reduce_from_paths,
    validate_measurement,
)


def digest(value):
    return sha256(value.encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    return sha256(path.read_bytes()).hexdigest()


def make_parent():
    fits, seals = {}, {}
    for key in CELLS:
        seed, arch, arm = key
        name = name_for(key)
        seals[name] = digest("generated terminal content " + name)
        fits[name] = {
            "ages": {
                age: {"new_checkpoint": {"tensor_sha256": digest(
                    f"generated checkpoint {seed}/{arch}" if age == "0" else f"{name}/{age}")}}
                for age in CHECKPOINT_AGES
            },
            "actual_selected_composite_gradient_and_AdamW_update": {str(u): {} for u in PARENT_OBSERVATIONS},
            "actual_optimizer_updates": 1536, "scalar_response_exposure": 1536 * 12 * 24,
        }
    return {
        "study": PARENT_STUDY, "lock_sha256": PARENT_LOCK, "readiness_sha256": PARENT_READINESS,
        "stage_pin": PARENT_STAGE, "prepare_sha256": PARENT_PREPARE, "terminal_safe_fit_sha256": seals,
        "matched_fit_telemetry_aggregate": fits, "all_30_matched_fit_terminals_authenticated": True,
        "all_fit_roles_completed_before_scored_data_opened": True,
        "all_parent_held_roles_remain_closed": True, "native_source_or_earlier_model_read": False,
    }


def make_canary(parent, protocol_pin):
    return {
        "study": STUDY, "protocol_sha256": protocol_pin, "parent_stage_sha256": parent["stage_pin"],
        "parent_prepare_sha256": parent["prepare_sha256"], "generated_only": True,
        "all_six_lanes_bit_identical": True, "no_parent_weight_or_held_files_opened": True,
        "passed": True, "verified_lanes": 6,
        "lanes": {f"{a}/{t}": {
            "optimizer_updates": 60, "audited_steps": list(CANARY_STEPS),
            "model_optimizer_gradient_bits_equal": True, "observer_wall_s": 3.0, "control_wall_s": 2.9,
            "conservative_projected_s": 199.0, "generated_tape_sha256": digest("generated canary tape"),
        } for a in ARCHITECTURES for t in ARMS},
        "allocator_peak": {"allocated_bytes": 90_000_000, "reserved_bytes": 100_000_000},
        "application_wall_s": 35.0,
        "runtime": {"cuda": "12.8", "device": "cuda", "gpu": "NVIDIA L4", "torch": "2.8.0+cu128",
                    "precision": "deterministic FP32 TF32 off", "sdpa_flash_enabled": True,
                    "optimizer_graph_captured": False},
    }


def create_sample(step, sample_index, arm, *, undefined_adam=False):
    g0, g1 = np.array([2., 0.]), np.array([0., 1.])
    reference = g0 + g1
    normalized = {}
    for name, weights in {
        "native": (1., 1.), "balanced": (np.sqrt(.5), np.sqrt(2.)),
        "reversed": (np.sqrt(2.), np.sqrt(.5)),
    }.items():
        unscaled = weights[0] * g0 + weights[1] * g1
        ratio = np.linalg.norm(reference) / np.linalg.norm(unscaled)
        normalized[name] = (float(weights[0] * ratio), float(weights[1] * ratio))
    same_state = {}
    for name, weights in normalized.items():
        aux = weights[0] * g0 + weights[1] * g1
        same_state[name] = (aux / np.linalg.norm(aux)).tolist()

    weights = normalized[arm] if arm != "native_teacher" else None
    auxiliary = reference if weights is None else weights[0] * g0 + weights[1] * g1
    scalar = np.array([1., -1.])
    complete = scalar + .25 * auxiliary
    positive_y = arm == "balanced" or (arm == "native_teacher" and sample_index % 2 == 0)
    adam_w = np.zeros(2) if undefined_adam else np.array([1., 1. if positive_y else -1.])
    return {
        "step": step, "decision_reason": "active",
        "applied_policy_weights": list(weights) if weights is not None else None,
        "same_state_auxiliary_factor_cosines": same_state,
        "selected_parent_observation_exact": True if step in PARENT_OBSERVATIONS else None,
        "measurement": align(g0, g1, scalar, reference, auxiliary, complete, adam_w, weights=weights),
    }


def make_terminal(index, parent, parent_pin, protocol_pin, *, undefined=False):
    key = CELLS[index]
    seed, arch, arm = key
    name = name_for(key)
    fit = parent["matched_fit_telemetry_aggregate"][name]
    return {
        "study": STUDY, "protocol_sha256": protocol_pin, "parent_development_sha256": parent_pin,
        "parent_terminal_sha256": parent["terminal_safe_fit_sha256"][name],
        "parent_prepare_sha256": parent["prepare_sha256"], "parent_stage_sha256": parent["stage_pin"],
        "cell": index, "seed": seed, "architecture": arch, "arm": arm, "status": "complete",
        "samples": [create_sample(u, i, arm, undefined_adam=undefined and i == 0)
                    for i, u in enumerate(SAMPLES)],
        "checkpoint_tensor_sha256": {a: fit["ages"][a]["new_checkpoint"]["tensor_sha256"]
                                     for a in CHECKPOINT_AGES},
        "parent_four_stage_bit_parity": True, "fit_updates": 1536,
        "timings": {"application_wall_s": 17.0 + index, "peak_allocated_bytes": 73_000_000 + index,
                    "peak_reserved_bytes": 90_000_000 + index},
        "opened_parent_weight_or_held_files": False,
    }


class FullAggregate(TestCase):
    def setUp(self):
        run = TemporaryDirectory(prefix="e349-reducer-generated-")
        self.addCleanup(run.cleanup)
        self.path = Path(run.name)
        self.protocol = Path(__file__).with_name("PROSPECTIVE_E349.md")
        self.protocol_pin = sha256(self.protocol.read_bytes()).hexdigest()
        self.parent_file = self.path / "parent.safe.json"
        self.canary_file = self.path / "canary.safe.json"
        self.cells = self.path / "cells"
        self.cells.mkdir()
        self.parent = make_parent()
        self.parent_pin = write(self.parent_file, self.parent)
        self.canary = make_canary(self.parent, self.protocol_pin)
        self.canary_pin = write(self.canary_file, self.canary)
        self.rows = [make_terminal(i, self.parent, self.parent_pin, self.protocol_pin)
                     for i in range(len(CELLS))]
        for row in self.rows:
            self.seal(row)

    def cell(self, ix):
        return self.cells / f"cell-{ix:02d}.safe.json"

    def seal(self, row):
        return write(self.cell(row["cell"]), row)

    def run_reduce(self):
        return reduce_from_paths(self.cells, self.parent_file, self.parent_pin,
                                 self.canary_file, self.canary_pin)

    def test_full_crossed_counts_and_cli_output(self):
        result = self.run_reduce()
        self.assertEqual(result["sampled_fit_states"], 240)
        self.assertEqual(len(result["verified_parent_terminal_sha256"]), 30)
        self.assertEqual(len(result["replay_terminal_sha256"]), 30)
        self.assertEqual(self.canary_pin, result["physical_canary_sha256"])
        across = result["actual_AdamW_paired_contrasts_across_architectures_descriptive"]
        key = "complete_denominator_balanced_minus_control_joint_downhill_fraction"
        self.assertEqual(across["balanced_minus_native_teacher"]["scheduled_pairs"], 80)
        self.assertEqual(across["balanced_minus_native_teacher"][key], .5)
        self.assertEqual(across["balanced_minus_reversed"][key], 1.)
        for architecture in ARCHITECTURES:
            data = result["by_architecture"][architecture]
            self.assertEqual(len(data["actual_AdamW_paired_contrasts_by_seed"]), 5)
            for seed in SEEDS:
                paired = data["actual_AdamW_paired_contrasts_by_seed"][str(seed)]
                self.assertEqual(paired["balanced_minus_native_teacher"][key], .5)
            arms = data["arms"]
            self.assertEqual(arms["balanced"]["sampled_states"], 40)
            hypothetical = arms["reversed"]["same_state_hypothetical_auxiliary"]["balanced"]
            self.assertEqual(hypothetical["all_states"]["complete_denominator_joint_downhill_fraction"], 1.)
            self.assertAlmostEqual(hypothetical["factor_cosines"]["factor_0"]["mean_over_defined"], np.sqrt(.5))
            self.assertAlmostEqual(arms["reversed"]["surfaces"]["actual_AdamW_step"]
                                   ["cosines"]["factor_1"]["mean_over_defined"], -np.sqrt(.5))
            table = arms["native_teacher"]["surface_joint_transitions"]
            self.assertEqual(table["auxiliary_to_complete_objective"]["both-downhill"]["other"], 40)
            self.assertEqual(table["complete_objective_to_actual_AdamW_step"]["other"]["both-downhill"], 20)
            ages = data["progression_by_zero_based_update"]
            self.assertEqual(ages["15"]["actual_AdamW_paired_contrasts"]["balanced_minus_native_teacher"][key], 1.)
            self.assertEqual(ages["0"]["actual_AdamW_paired_contrasts"]["balanced_minus_native_teacher"][key], 0.)

        text = json.dumps(result)
        for forbidden in ('"samples":', '"directions":', '"applied_policy_weights":'):
            self.assertNotIn(forbidden, text)
        output = self.path / "out.safe.json"
        cmd = (sys.executable, "-B", str(Path(__file__).with_name("reduce_e349.py")),
               "--cells", str(self.cells), "--parent-development", str(self.parent_file),
               "--parent-development-sha256", self.parent_pin, "--canary", str(self.canary_file),
               "--canary-sha256", self.canary_pin, "--output", str(output))
        subprocess.run(cmd, check=True, capture_output=True)
        self.assertEqual(json.loads(output.read_text()), result)
        self.assertEqual(output.stat().st_mode & 0o777, 0o600)
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_undefined_suppresses_full_denominator_rate_and_pair(self):
        self.seal(make_terminal(1, self.parent, self.parent_pin, self.protocol_pin, undefined=True))
        result = self.run_reduce()["by_architecture"]["K4-adaptive"]
        m = result["arms"]["balanced"]["surfaces"]["actual_AdamW_step"]["joint"]
        self.assertEqual((m["scheduled"], m["defined"], m["joint_downhill"], m["undefined"]), (40, 39, 39, 1))
        self.assertIsNone(m["complete_denominator_joint_downhill_fraction"])
        paired = result["actual_AdamW_paired_contrasts"]["balanced_minus_native_teacher"]
        self.assertEqual((paired["scheduled_pairs"], paired["undefined_pairs"]), (40, 1))
        self.assertIsNone(paired["complete_denominator_balanced_minus_control_joint_downhill_fraction"])

    def test_malformed_replay_and_wrong_parent_bindings_fail(self):
        def mutate(path, key, value, wanted):
            original = deepcopy(self.rows[0])
            target = original
            for p in path:
                target = target[p]
            target[key] = value
            self.seal(original)
            with self.assertRaisesRegex(ValueError, wanted):
                self.run_reduce()

        mutate((), "parent_terminal_sha256", digest("other cell"), "parent_parity_or_scope")
        mutate(("checkpoint_tensor_sha256",), "768", digest("other tensor"), "parent_parity_or_scope")
        mutate((), "opened_parent_weight_or_held_files", True, "parent_parity_or_scope")
        mutate(("samples", 0), "step", 15, "ordinal_or_parent_observation")
        mutate(("samples", 0), "selected_parent_observation_exact", False, "ordinal_or_parent_observation")
        mutate(("samples", 1), "selected_parent_observation_exact", True, "ordinal_or_parent_observation")
        mutate(("samples", 0, "measurement", "directions", "auxiliary"), "factor_signs",
               ["uphill", "uphill"], "surface_factor_sign_mismatch")
        mutate(("samples", 0, "measurement", "directions", "auxiliary", "cosines"), "factor_0", 1.1,
               "invalid_surface_norm_or_cosine")
        mutate(("samples", 0, "measurement"), "combined_minus_component_L2", 3.,
               "composition_audit_failed")
        mutate(("samples", 0, "measurement"), "analytic_applied_matches_measured_sign", [False, True],
               "analytic_applied_sign_accounting_changed")

    def test_fallback_reconstruction_must_have_equal_signs(self):
        modified = deepcopy(self.rows[0])
        sample = modified["samples"][0]
        sample["decision_reason"] = "unengaged_symmetric_direction"
        sample["same_state_auxiliary_factor_cosines"]["balanced"] = [-.5, .5]
        self.seal(modified)
        with self.assertRaisesRegex(ValueError, "fallback_hypothetical_signs"):
            self.run_reduce()

    def test_input_sha_roster_links_and_missing_receipt_stop(self):
        changed = dict(self.canary, all_six_lanes_bit_identical=False)
        changed_pin = write(self.canary_file, changed)
        with self.assertRaisesRegex(ValueError, "input_sha256_changed"):
            self.run_reduce()
        self.canary_pin = changed_pin
        with self.assertRaisesRegex(ValueError, "unqualified_or_mismatched"):
            self.run_reduce()
        corrupted_lane = deepcopy(self.canary)
        corrupted_lane["lanes"]["T1-adaptive/reversed"]["audited_steps"][0] = 1
        self.canary_pin = write(self.canary_file, corrupted_lane)
        with self.assertRaisesRegex(ValueError, "physical_lane_scope"):
            self.run_reduce()
        self.canary_pin = write(self.canary_file, self.canary)
        self.cell(0).unlink()
        with self.assertRaisesRegex(ValueError, "requires_exact_30"):
            self.run_reduce()
        self.cell(0).symlink_to(self.cell(1))
        with self.assertRaisesRegex(ValueError, "linked_input"):
            self.run_reduce()

    def test_resolution_ties_and_near_zero_disagreements_preserved(self):
        measurement = create_sample(0, 0, "native_teacher")["measurement"]
        measurement["directions"]["auxiliary"]["cosines"]["factor_0"] = RESOLUTION
        measurement["directions"]["auxiliary"]["factor_signs"][0] = "near-zero"
        measurement["analytic_applied_auxiliary_factor_cosines"][0] = RESOLUTION * 1.001
        measurement["analytic_applied_matches_measured_sign"][0] = False
        verified, analytic, _ = validate_measurement(measurement)
        self.assertEqual((verified["auxiliary"]["factors"][0], analytic[0]), ("near-zero", "downhill"))
        changed = deepcopy(self.rows[0])
        changed["samples"][0]["measurement"] = measurement
        self.seal(changed)
        merged = self.run_reduce()["by_architecture"]["K4-adaptive"]["arms"]["native_teacher"]
        tally = merged["analytic_applied_vs_measured_auxiliary"]["factor_0"]
        self.assertEqual(tally["near_zero_involved_in_mismatch"], 1)
        self.assertEqual(tally["strict_opposite_sign_mismatches"], 0)


if __name__ == "__main__":
    main(verbosity=2)
