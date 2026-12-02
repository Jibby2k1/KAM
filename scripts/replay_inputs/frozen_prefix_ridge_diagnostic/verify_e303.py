"""Verify E303 custody and calculations from the public aggregate."""

import json
import math
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RECEIPTS = {
    "aggregate.json": "59c2ba9ad711d86b4ce79289c334b775a9dc38f1dbfe777ab184b63b83e00885",
    "calibration-seal.json": "ae7c8d90b0f86d1dcb02c420d9ef097d493c18df7db807611580a2bb46fcc1a2",
    "endpoint-replay.json": "a02905061c4b779ce665ea225f61bf2dd7455d8de8023cfd83dbd868e92c99d4",
    "LOCK_E303.json": "e051cbb0e4419afdf3e28e93513b4c963455b979efaed77e18418baeba9675a9",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, pin):
    wire = path.read_bytes()
    require(sha256(wire).hexdigest() == pin, f"Receipt digest differs for {path.name}")
    return json.loads(wire)


def close(left, right):
    return math.isclose(left, right, rel_tol=2e-14, abs_tol=2e-14)


def main():
    reports = {name: verified(ROOT / name, pin) for name, pin in RECEIPTS.items()}
    agg = reports["aggregate.json"]
    cal = reports["calibration-seal.json"]
    end = reports["endpoint-replay.json"]
    lock = reports["LOCK_E303.json"]
    require(all(report["study"] == lock["study"] and report["lock_sha256"] == RECEIPTS["LOCK_E303.json"]
                for report in (agg, cal, end)), "Cross-receipt study or lock differs")
    require(agg["calibration_fixed_before_assessment"] and not agg["e290_original_held_roles_opened"]
            and not end["held_roles_opened"] and not end["fresh_roles_constructed"]
            and not cal["assessment_constructed"] and not cal["weights_updated"]
            and not agg["parameters_updated"]
            and not agg["raw_tapes_predictions_alignment_matrices_or_model_tensors_exported"]
            and not agg["e290_competence_preserved"]["passed"]
            and agg["e290_competence_preserved"]["passing_same_paired_seed_count"] == 0,
            "Endpoint or holdout boundary differs")
    require(agg["endpoint_replay_sha256"] == cal["endpoint_replay_sha256"] == RECEIPTS["endpoint-replay.json"]
            and agg["calibration_sha256"] == RECEIPTS["calibration-seal.json"],
            "Pre-assessment chain differs")
    original = verified(ROOT.parent / "joint_prefix_ridge_development" / "development-seal.json",
                        lock["e290_failed_development_sha256"])
    require(end["e290_terminal_pins"] == original["terminal_pins"]
            and agg["e290_competence_preserved"] == original["competence"]
            and agg["e290_development_sha256"] == end["e290_development_sha256"]
            == lock["e290_failed_development_sha256"]
            and end["exact_final_development_endpoints_replayed"] == len(end["endpoint_aggregates"])
            == len(original["per_fit_receipts"]) == 20, "Inherited replay scope differs")
    final_update = str(original["fixed_terminal_updates"])
    for name, row in end["endpoint_aggregates"].items():
        require(row["metrics"] == original["per_fit_receipts"][name]["development_curve"][final_update],
                f"Inherited endpoint differs for {name}")

    grid = cal["ridge_grid"]
    require(grid == lock["ridge_grid"], "Regularizer grid differs")
    chosen = {}
    for name, curve in cal["calibration_curve_late_nmse"].items():
        require(set(curve) == set(grid), f"Calibration grid differs for {name}")
        chosen[name] = min(grid, key=lambda key: (curve[key]["pooled_late_nmse"], -float(key)))
    require(chosen == cal["selected_lambdas"] == agg["selected_lambdas"], "Calibration selection differs")
    custody = agg["generated_source_custody"]
    require(custody["bare_input_alphabet_covered"] == custody["bare_alphabet_size"] == 104976,
            "Finite bare alphabet differs")
    roles = custody["roles"]
    require(roles["calibration"]["wire_commitment"] == cal["calibration_tape"]
            and roles["assessment"]["wire_commitment"] == agg["assessment_tape"]
            and cal["calibration_tape"]["x_sha256"] != agg["assessment_tape"]["x_sha256"],
            "Fresh tape chains differ")
    for name in ("calibration", "assessment"):
        role = roles[name]
        require(role["complete_row_overlap_with_prior_roles"] == role["episode_overlap_with_prior_roles"] == 0
                and role["wire_commitment"]["episodes"] == 384
                and role["unique_complete_rows_within_role"] == role["bare_input_rows_repeated_from_prior_roles"]
                == role["observations"] == 9216, f"Fresh custody differs for {name}")

    result = agg["result"]
    scores = result["absolute_scores"]
    values = {}
    denominator = agg["analytic_nMSE_normalizer"]["value"]
    for name, arms in scores.items():
        values[name] = {}
        for mode, record in arms.items():
            for moments in [record["pooled_model_episode_pairs"], *record["by_seed"].values()]:
                require(all(close(row["mse"] / denominator, row["nmse"])
                            and close(row["rmse"] ** 2, row["mse"]) for row in moments.values()),
                        f"Normalization differs for {name}/{mode}")
            values[name][mode] = record["pooled_model_episode_pairs"]["late"]["nmse"]
    comparisons = result["paired_differences"]
    for label, entry in comparisons.items():
        left = scores[entry["left"][0]][entry["left"][1]]["pooled_model_episode_pairs"]
        right = scores[entry["right"][0]][entry["right"][1]]["pooled_model_episode_pairs"]
        for window, row in entry["windows"].items():
            effects = tuple(row["by_seed_nmse_difference"].values())
            ave = sum(effects) / len(effects)
            endpoints = row["paired_crossed_dyad_and_seed_95_interval"]
            require(close(left[window]["nmse"] - right[window]["nmse"], ave)
                    and close(row["left_minus_right_nmse"], ave)
                    and row["favorable_negative_seeds"] == sum(effect < 0 for effect in effects)
                    and len(effects) == 5 and len(endpoints) == 2 and endpoints[0] <= endpoints[1]
                    and row["episode_dyads"] == 192 and row["episodes"] == 384,
                    f"Paired arithmetic differs for {label}/{window}")
    rotations = [r["co_rotation_unchanged_prediction_max_error_at_0.25"]
                 for arms in result["alignment_sensitivity"].values() for r in arms.values()]
    require(len(rotations) == 10 and max(rotations) <= lock["rotation_replay_tolerance"],
            "Co-rotation preservation differs")
    print(json.dumps({
        "status": "verified-public-aggregate",
        "original_development_endpoints": 20,
        "selected_lambda": chosen,
        "new_roles": 2,
        "episodes_per_role": 384,
        "paired_contrasts": len(comparisons),
        "max_prediction_delta_under_co_rotation": max(rotations),
        "late_nmse": values,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
