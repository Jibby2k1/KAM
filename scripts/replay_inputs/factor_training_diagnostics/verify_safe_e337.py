"""Recompute E337 summary and registered decisions from the exact safe aggregate."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, hypot, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

RESULT = "695975ceb27183870ee2a8052562b1ddfcb4743dc2ba957bf36b68889a300222"
PROTOCOL = "36b270e05af167abdfd8657825dc5973d7ee10a6040f8f27f573ee19b70dc552"
E320 = "c0ee29e188f847b5b13bc96566cea8a3aceb3cf59b5f1c131c2596b8dcf49c11"
SEEDS = (320031, 320047, 320059, 320063, 320087)
ARCHES = ("K4-adaptive", "T1-adaptive")
AGES = ("0", "256", "768", "1536")
OBJECTIVES = ("crossed", "scalar", "teacher")
SURFACES = ("pre_head_32", "raw_4", "normalized_4", "oracle_teacher_features",
            "raw_unmodulated_scalars", "crossed_cue_features")
DELTAS = {
    "positive_diagonal_over_identity": ("normalized_4", "positive_diagonal", "normalized_4", "raw_identity"),
    "signed_over_positive_diagonal": ("normalized_4", "signed_diagonal", "normalized_4", "positive_diagonal"),
    "affine_over_signed_diagonal": ("normalized_4", "joint_affine", "normalized_4", "signed_diagonal"),
    "raw_affine_over_normalized_affine": ("raw_4", "joint_affine", "normalized_4", "joint_affine"),
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(a, b, label="aggregate_arithmetic"):
    require(isclose(a, b, rel_tol=1e-9, abs_tol=3e-11), label)


def pinned(path, digest):
    content = path.read_bytes()
    require(sha256(content).hexdigest() == digest, "pinned_input_changed")
    return content


def floor_rank(eigenvalues):
    floor = max(1e-10, 1e-6 * fsum(eigenvalues) / len(eigenvalues))
    return floor, sum(x > floor for x in eigenvalues)


def verify_covariance(surface, surface_name):
    dimension = 32 if surface_name == "pre_head_32" else 4
    eig = surface["calibration_cov_eigenvalues"]
    require(len(eig) == dimension and eig == sorted(eig), "feature_calibration_eigenvalues")
    floor, rank = floor_rank(eig)
    close(floor, surface["calibration_eigen_floor"], "feature_calibration_floor")
    require(rank == surface["calibration_effective_rank"], "feature_calibration_effective_rank")

    powers = surface["mask_energy_0_through_15"]
    require(len(powers) == 16 and all(x >= 0 and isfinite(x) for x in powers), "unsigned_Walsh_powers")
    close(fsum(powers), surface["total_feature_energy"], "safe_Walsh_Parseval")
    for index, (block, mask) in enumerate(zip(surface["by_teacher_factor"], (3, 12))):
        require(block["mask"] == mask and block["teacher_block_energy"] > 0, "teacher_block_mapping")
        close(block["learner_walsh_block_energy"], powers[mask], "teacher_mask_power")
        teacher_eig = block["teacher_calibration_eigenvalues"]
        require(len(teacher_eig) == 2 and teacher_eig == sorted(teacher_eig), "teacher_calibration_eigenvalues")
        teacher_floor, teacher_rank = floor_rank(teacher_eig)
        close(teacher_floor, block["teacher_eigen_floor"], "teacher_calibration_floor")
        require(teacher_rank == block["teacher_calibration_effective_rank"] == 2, "teacher_calibration_full_rank")
        raw = block["raw_singular_values"]
        for values in (raw, block["calibration_whitened_singular_values"]):
            require(len(values) == 2 and all(isfinite(v) for v in values) and values[0] >= values[1] >= 0,
                    "valid_descending_singular_strengths")
        close(fsum(x * x for x in raw), block["signed_covariance_frobenius"] ** 2,
              "raw_singular_frobenius_identity")
        if dimension == 4:
            signed = block["signed_4d_by_2d"]
            require(len(signed) == 4 and all(len(row) == 2 for row in signed), "safe_signed_covariance_shape")
            # Independent 2x2 Gram singular-value computation. Cauchy–Binet
            # avoids cancellation for a weak second singular direction.
            xx = fsum(a * a for a, _ in signed)
            yy = fsum(b * b for _, b in signed)
            xy = fsum(a * b for a, b in signed)
            top = sqrt(max(0.0, (xx + yy + hypot(xx - yy, 2 * xy)) / 2))
            det = fsum((a * d - b * c) ** 2 for (a, b), (c, d) in combinations(signed, 2))
            second = sqrt(det) / top if top else 0.0
            close(raw[0], top, "safe_covariance_top_singular_recomputed")
            close(raw[1], second, "safe_covariance_second_singular_recomputed")
            low = 2 * index
            close(sqrt(fsum(v * v for row in signed[low:low + 2] for v in row)),
                  block["matching_coordinate_frobenius"], "matching_coordinate_frobenius")
            close(sqrt(fsum(v * v for row in signed[2-low:4-low] for v in row)),
                  block["other_coordinate_frobenius"], "other_coordinate_frobenius")


def decomposition(surface, block):
    fields = surface["raw_coordinate_error_decomposition"]
    slice_block = slice(2 * block, 2 * block + 2)
    denom = fsum(fields["teacher_energy"][slice_block])
    require(denom > 0, "positive_block_null_energy")
    for i in range(2 * block, 2 * block + 2):
        normalized_error = fields["raw_error"][i]
        offset = fields["offset"][i]
        z, t = (fields[k][i] for k in ("learner_std", "teacher_std"))
        cov = fields["signed_covariance"][i]
        close(normalized_error, offset + z * z + t * t - 2 * cov, "raw_covariance_error_identity")
        close(normalized_error, offset + fields["standard_deviation_difference"][i] +
              fields["signed_covariance_deficit"][i], "raw_scale_alignment_decomposition")
    error = fsum(fields["raw_error"][slice_block]) / denom
    close(1 - error, surface["r2_by_block"]["raw_identity"][block], "direct_block_r2_identity")
    return {key: fsum(fields[key][slice_block]) / denom for key in
            ("offset", "standard_deviation_difference", "signed_covariance_deficit", "raw_error")}


def audit_intervals(d, arch, block, fits):
    old = d["final_teacher_intervals"][arch][str(block)]
    levels = ("pre_head_32", "raw_4", "normalized_4")
    names = set(DELTAS) | {"absolute_affine_r2_" + name for name in levels}
    require(set(old) == names, "registered_contrast_inventory")
    recomputed = {}
    for name, rec in old.items():
        if name in DELTAS:
            a, kp, b, kq = DELTAS[name]
            points = [f[a]["r2_by_block"][kp][block] - f[b]["r2_by_block"][kq][block] for f in fits]
        else:
            level = name[len("absolute_affine_r2_"):]
            points = [f[level]["r2_by_block"]["joint_affine"][block] for f in fits]
        require(len(rec["each_seed"]) == 5, "interval_matched_seed_count")
        for actual, expected in zip(rec["each_seed"], points):
            close(actual, expected, "point_reconstruction_from_per_fit_safe_metrics")
        close(rec["paired_mean"], mean(points), "matched_seed_mean")
        strict = sum(value > 0 for value in rec["each_seed"])
        require(strict == rec["strict_positive_seed_count"], "positive_seed_count")
        for field in ("fixed_seed_interval_95", "crossed_seed_sensitivity_interval_95"):
            confidence = rec[field]
            require(len(confidence) == 2 and all(isfinite(x) for x in confidence) and confidence[0] <= confidence[1],
                    "archived_interval_schema")
        if name in DELTAS:
            gate = rec["paired_mean"] >= .10 and rec["fixed_seed_interval_95"][0] > 0 and strict >= 4
            require(rec["practically_substantial"] is gate, "registered_substantial_gate")
        else:
            gate = rec["paired_mean"] >= .25
            require(rec["passes_informative_point_r2"] is gate, "registered_functional_gate")
        recomputed[name] = {
            "each_fixed_seed": rec["each_seed"], "mean": rec["paired_mean"],
            "fixed_seed_interval_95": rec["fixed_seed_interval_95"],
            "crossed_seed_sensitivity_interval_95": rec["crossed_seed_sensitivity_interval_95"],
            "strict_positive_seeds": strict, "passes_registered_threshold": gate,
        }
    return recomputed


def verify(d):
    expected_keys = {f"{seed}/{arch}/{obj}" for seed, arch, obj in product(SEEDS, ARCHES, OBJECTIVES)}
    by_fit = d["by_fit"]
    require(set(by_fit) == expected_keys and all(set(fit) == set(AGES) for fit in by_fit.values()), "exact_30_by_4_inventory")
    require(d["status"] == "completed_development_only" and d["original_E320_development_sha256"] == E320
            and d["all_120_original_model_tensor_digests_rebound_twice"] is True
            and d["all_exact_original_development_endpoint_replays"] == 120
            and 0 <= d["max_original_balanced_support_abs_difference"] <= 5e-6
            and d["original_release_decision_retained"] is False
            and d["held_roles_read_or_generated"] is False
            and d["raw_activations_or_direction_rows_written"] is False, "replay_scope")
    source = d["source"]
    require(source["development_role_only"] is True and source["source_roles_disjoint"] is True
            and source["calibration_groups"] == 96 and source["assessment_groups"] == 192
            and source["complete_cue_views_per_group"] == 16
            and source["eligible_antipodal_groups_before_exclusions"] == 1071
            and source["excluded_groups_from_E320_balanced_fixture"] == 18
            and source["eligible_group_count"] == 1053, "source_role_counts")
    norm_deltas = []
    for fit in by_fit.values():
        for point in fit.values():
            outcomes = point["surfaces"]
            require(set(outcomes) == set(SURFACES) | {"global_rms_raw_4"}, "seven_probe_surfaces")
            for name in SURFACES:
                verify_covariance(outcomes[name], name)
            opt = point["global_rescale_control"]
            require(opt["defined"] is True and opt["absolute_ridge_floor_inactive_in_both"] is True
                    and 0 <= opt["max_prediction_delta"] <= 2e-6, "global_linear_rescale_check")
            norm_deltas.append(opt["max_prediction_delta"])
            for block in (0, 1):
                for name in ("normalized_4", "raw_4"):
                    decomposition(outcomes[name], block)
                oracle = outcomes["oracle_teacher_features"]["r2_by_block"]
                require(oracle["raw_identity"][block] == 1
                        and 0.9999999 <= oracle["joint_affine"][block] <= 1.0,
                        "positive_exact_teacher_oracle")
                for name in ("crossed_cue_features", "raw_unmodulated_scalars"):
                    close(outcomes[name]["r2_by_block"]["joint_affine"][block], 0, "balanced_affine_negative_control")

    summary = {}
    for arch in ARCHES:
        fits = [by_fit[f"{seed}/{arch}/teacher"]["1536"]["surfaces"] for seed in SEEDS]
        blocks = {}
        for block in (0, 1):
            contrasts = audit_intervals(d, arch, block, fits)
            reports = []
            scale_rows, bias_rows = [], []
            for seed, f in zip(SEEDS, fits):
                u = f["normalized_4"]
                moment = u["by_teacher_factor"][block]
                scale_rows.append(decomposition(u, block))
                bias_rows.append(u["r2_by_block"]["bias_only"][block] - u["r2_by_block"]["raw_identity"][block])
                strength = moment["calibration_whitened_singular_values"]
                energy = moment["learner_walsh_block_energy"] / moment["teacher_block_energy"]
                all_probe_points_low = all(f[name]["r2_by_block"]["joint_affine"][block] < .10
                                           for name in ("pre_head_32", "raw_4", "normalized_4"))
                reports.append({
                    "seed": seed, "mask": moment["mask"], "mask_energy_over_teacher_block_energy": energy,
                    "raw_cross_covariance_singular_values": moment["raw_singular_values"],
                    "calibration_whitened_singular_values": strength,
                    "normalized_affine_r2": u["r2_by_block"]["joint_affine"][block],
                    "descriptive_low_power_and_all_affine_points_low": energy < .01 and all_probe_points_low,
                })
            blocks[str(block)] = {
                "contrasts": contrasts,
                "terminal_fit_block_strengths": reports,
                "mean_error_components_in_zero_reference_units": {
                    label: mean(row[label] for row in scale_rows) for label in scale_rows[0]},
                "mean_bias_only_gain": mean(bias_rows),
                "number_seed_fits_affine_r2_at_least_point25": sum(x["normalized_affine_r2"] >= .25 for x in reports),
                "all_fixed_affine_interval_uppers_below_point10": all(
                    value["fixed_seed_interval_95"][1] < .10 for key, value in contrasts.items()
                    if key.startswith("absolute_affine_r2_")),
            }
        both = [seed for seed, feature in zip(SEEDS, fits)
                if min(feature["normalized_4"]["r2_by_block"]["joint_affine"]) >= .25]
        summary[arch] = {"blocks": blocks, "seeds_both_blocks_at_least_point25": both,
                         "mean_worst_block_normalized_affine_r2": mean(
                            min(f["normalized_4"]["r2_by_block"]["joint_affine"]) for f in fits)}
    return {
        "study": d["study"], "telemetry_sha256": RESULT, "protocol_sha256": PROTOCOL,
        "snapshot_entries": 120, "verified_attestation_endpoint_replays": 120,
        "reported_max_original_replay_difference": d["max_original_balanced_support_abs_difference"],
        "probe_rows_per_snapshot": (96 + 192) * 16, "all_calibration_RMS_controls_passing": len(norm_deltas),
        "max_raw_global_RMS_rescale_prediction_difference": max(norm_deltas),
        "source": source, "architecture": summary,
        "scope": "Standard-library safe-data checks only. Bootstrap draws and model execution were not replayed.",
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("telemetry", type=Path)
    p.add_argument("prospective", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    pinned(args.prospective, PROTOCOL)
    out = verify(json.loads(pinned(args.telemetry, RESULT)))
    payload = json.dumps(out, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
