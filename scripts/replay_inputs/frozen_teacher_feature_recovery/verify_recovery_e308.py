"""Verify assessment custody, paired arithmetic and the registered recovery gate."""

from gzip import decompress
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parent
PINS = {
    "endpoint-replay.json": "56c1c9988b9c09f2a4500dd09908d8e0354a269cc97d5dac908648ea1115fecc",
    "calibration-seal.json": "66150b258e687b78360cf9d9335340d941b6c98d1f9a51ea44d485156c4411b7",
    "aggregate.json": "7e1bf0ee92e3376bbb582353acc72b81c1a62fc819321972c2645681d60843a5",
}


def load(name):
    wire = (ROOT / name).read_bytes()
    if sha256(wire).hexdigest() != PINS[name]:
        raise ValueError(f"Receipt digest differs for {name}")
    return json.loads(wire)


def main():
    endpoints = load("endpoint-replay.json")
    calibration = load("calibration-seal.json")
    aggregate = load("aggregate.json")
    lock_bytes = (ROOT / "LOCK_E308.json").read_bytes()
    lock = sha256(lock_bytes).hexdigest()
    protocol = decompress((ROOT / "protocol-registered.md.gz").read_bytes())
    assert sha256(protocol).hexdigest() == json.loads(lock_bytes)["prospective_sha256"]
    assert endpoints["lock_sha256"] == calibration["lock_sha256"] == aggregate["lock_sha256"] == lock
    assert endpoints["study"] == calibration["study"] == aggregate["study"]
    assert aggregate["endpoint_replay_sha256"] == calibration["endpoint_replay_sha256"] == PINS["endpoint-replay.json"]
    assert aggregate["calibration_sha256"] == PINS["calibration-seal.json"]
    assert aggregate["assessments_use_picks_from_calibration_only"] and not calibration["assessment_constructed"]
    assert not any(aggregate[field] for field in ("frozen_encoder_parameters_changed",
        "original_e290_held_constructed", "probe_weights_or_raw_input_or_observations_exported"))
    assert not endpoints["e290_original_held_opened"] and not endpoints["e308_production_roles_constructed"]
    assert endpoints["frozen_checkpoints"] == 20 and calibration["probe_optimizers_completed"] == 21
    roles = aggregate["source_direction_roles"]
    assert roles == calibration["source_direction_roles"]
    assert sum(v["ordered_scalar_tuples"] for v in roles.values()) == 6561
    assert sum(v["bare_nine_token_rows"] for v in roles.values()) == 104976
    for name, episodes in (("fit", 768), ("calibration", 384), ("assessment", 384)):
        row = aggregate["generated_source_custody"]["roles"]["E308-" + name]
        pin = aggregate["assessment_tape"] if name == "assessment" else calibration[name + "_tape"]
        assert row["wire_commitment"] == pin and pin["episodes"] == episodes
        assert row["episode_overlap_with_prior_roles"] == row["complete_row_overlap_with_prior_roles"] == 0

    result = aggregate["results"]
    table = {}
    for lane, variants in result["probe_prefix_and_control_metrics"].items():
        variant, = set(variants) & {"selected", "oracle", "zero"}
        values = variants[variant]
        rsq = {seed: row["teacher_r2_against_zero"] for seed, row in values["teacher_reconstruction"].items()}
        for rec in values["teacher_reconstruction"].values():
            assert isclose(rec["teacher_r2_against_zero"],
                           1 - rec["mse_squared_euclidean"] / rec["teacher_zero_baseline_mse"], abs_tol=2e-12)
        delta = values["paired_nmse_differences"]["selected_minus_same_feature_prior_only"]["late"]
        observed = values["prefix_nmse"]
        prior = observed["prior_only"]["pooled"]["late"]["nmse"]
        selected = observed["selected_lambda"]["pooled"]["late"]["nmse"]
        assert isclose(selected - prior, delta["left_minus_right_nmse"], abs_tol=2e-14)
        if lane in result["selected_recovery_decisions"]:
            good_feature = {seed for seed, value in rsq.items() if value >= 0.25}
            good_prefix = {seed for seed, value in delta["by_seed_nmse_difference"].items() if value <= -0.05}
            both = good_feature & good_prefix
            expected = {"teacher_r2_seed_count": len(good_feature), "prefix_gain_seed_count": len(good_prefix),
                        "same_paired_seed_count": len(both), "same_paired_seeds": sorted(both),
                        "strong_recovery_passed": len(both) >= 4 and delta["paired_crossed_dyad_and_seed_95_interval"][1] < 0}
            assert expected == result["selected_recovery_decisions"][lane] == values["strong_recovery_decision"]
        table[lane] = {"teacher_mean_r_squared": fmean(rsq.values()), "prior_late_nmse": prior,
                       "selected_late_nmse": selected, "selected_lambda": values["calibration_picked_lambda"]}
    print(json.dumps({"gates": result["selected_recovery_decisions"], "assessment": table,
                      "original_e290_held_opened": False}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
