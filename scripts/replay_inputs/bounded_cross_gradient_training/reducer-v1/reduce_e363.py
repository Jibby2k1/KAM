"""Authenticate and reduce the fixed E363 development cells using the CPU only."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from math import fsum, isfinite
import os
from pathlib import Path
from random import Random
import re
from struct import pack


STUDY = "kam-e363-bounded-cross-normalization-development-v1"
GENERATED_STUDY = "kam-e360-bounded-cross-normalization-v1"
GENERATED_PROTOCOL = "4bbf77e3d34f1aa4025e4fd4556b697f3a829fca41ab42b4c603b32496b1ba01"
GENERATED_ARMS = ('native_teacher','blocked_cross_gradient','amplified_cross_gradient')
PROTOCOL = "eb998d9642dd4f5bea730d926a13e43449a2cd35f4f82b25815f5b64e935e2f8"
E349_STAGE = "65eccf90dddb006e49d12b505199b92db31432ae02f3550ac3980059bc610338"
E340_STUDY = "kam-e340-factor-gradient-redistribution-v1"
E340_STAGE = "042f12d1ddd12b877acdf62ca8840d3852868eb52871767ed83b1a3300832e35"
E340_LOCK = "eef45eba3bbff60d758928b7a5d4a9bd514289d5f1b965955fe63fb98b5ee911"
E340_PREPARED = "9413bd0ed46ccdcbb7fd260f8879e4f05155a7262c043b9a45330b8a87506be8"
E340_DEVELOPMENT = "cd62eff5032258f22f7f11254e3e640fa56ddcfe2d2ee5d8c5a25b231f05e44e"
NATIVE, BLOCKED, AMPLIFIED = ARMS = ("native_teacher", "decreased_cross_gradient", "increased_cross_gradient")
ARCHES = ("K4-adaptive", "T1-adaptive")
SEEDS = (340031, 340047, 340059, 340063, 340087)
CELLS = tuple((seed, arch, arm) for seed in SEEDS for arch in ARCHES for arm in ARMS)
PARAMETERS = {"K4-adaptive": 12485, "T1-adaptive": 12506}
AGES = (0, 256, 768, 1536)
UPDATES = 1536
GROUPS, CALIBRATION, EPISODES = 192, 96, 384
RESAMPLES, GROUP_BOOTSTRAP, EPISODE_BOOTSTRAP = 4096, 363103, 363107
GAIN, BOTH_FACTORS, FAVORABLE, CAUSAL_MARGIN = .10, .25, 4, .02
ACTIVE = "active"
REASONS = {ACTIVE, "small_or_cancelled_gradient", "out_of_range_radial_scaling",
           "insufficient_symmetric_separation", "actual_norm_mismatch"}
RUNTIME = {"cuda": "12.8", "device": "cuda", "gpu": "NVIDIA L4", "optimizer_graph_captured": False,
           "precision": "deterministic FP32 TF32 off", "sdpa_flash_enabled": True, "torch": "2.8.0+cu128"}
HEX = re.compile(r"[0-9a-f]{64}\Z")
TERM_NAME = "terminal.safe.json"
SCORE_NAME = "development.private.json"
TERM_FIELDS = {
    "study", "protocol_sha256", "cell", "seed", "architecture", "arm", "status", "runtime",
    "E340_preparation_sha256", "E340_development_sha256", "E360_generated_receipt_sha256",
    "private_score_sha256", "fit_updates", "parameters", "active_update_fraction", "arm_update_decisions",
    "mean_off_diagonal_output_grad_norm", "mean_parameter_separation_ratio",
    "max_applied_auxiliary_norm_relative_error", "ages", "native_control_exact_ages",
    "distinct_prefix_causal_probe", "fit_timing", "probe_wall_s", "probe_cuda_s", "allocator_peak",
    "application_wall_s", "earlier_checkpoint_weights_or_held_opened",
}
ERR = "normalized_affine_sse_by_ordered_group_and_block"
NULL = "teacher_null_sse_by_ordered_group_and_block"
LATE = "native_late_nmse_by_ordered_episode"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def exact_fields(value, required, reason):
    need(type(value) is dict and set(value) == set(required), reason)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def pin(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def nonnegative(value):
    return number(value) and value >= 0


def positive(value):
    return number(value) and value > 0


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate_json_object_field")
        result[key] = value
    return result


def finite_tree(value):
    if type(value) is dict:
        return all(finite_tree(item) for item in value.values())
    if type(value) in (list, tuple):
        return all(finite_tree(item) for item in value)
    return value is None or type(value) in (str, bool) or number(value)


def read_json(path, *, expected=None, max_bytes=2_500_000):
    need(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= max_bytes,
         "unavailable_or_overbound_input")
    payload = path.read_bytes()
    need(0 < len(payload) <= max_bytes, "input_size_changed_during_read")
    sha = digest(payload)
    need(expected is None or (pin(expected) and expected == sha), "input_sha256_changed")
    parsed = json.loads(payload, object_pairs_hook=unique_object)
    need(type(parsed) is dict and finite_tree(parsed), "invalid_or_nonfinite_input_json")
    return parsed, sha


def frozen_inputs(prepared_path, parent_path, canary_path, canary_sha):
    prepared, _ = read_json(prepared_path, expected=E340_PREPARED)
    parent, _ = read_json(parent_path, expected=E340_DEVELOPMENT)
    canary, _ = read_json(canary_path, expected=canary_sha)
    need(prepared["study"] == parent["study"] == E340_STUDY and
         prepared["stage_pin"] == parent["stage_pin"] == E340_STAGE and
         prepared["lock_sha256"] == parent["lock_sha256"] == E340_LOCK and
         parent["prepare_sha256"] == E340_PREPARED and prepared["complete_fit_slots"] == 30 and
         prepared["old_model_or_held_access"] is parent["old_model_or_held_access"] is False and
         parent["native_source_or_earlier_model_read"] is False and
         parent["all_parent_held_roles_remain_closed"] is True and
         parent["all_30_matched_fit_terminals_authenticated"] is True and
         parent["all_fit_roles_completed_before_scored_data_opened"] is True and
         (parent["assessment_pairing_group_count"], parent["causal_episode_count"], parent["bootstrap_draws"]) ==
         (GROUPS, EPISODES, RESAMPLES), "parent_generated_custody_or_roster_changed")
    old_cells = {f"{seed}/{arch}/{arm}" for seed in SEEDS for arch in ARCHES
                 for arm in (NATIVE, "balanced", "reversed")}
    need(set(parent["matched_fit_telemetry_aggregate"]) == set(parent["terminal_safe_fit_sha256"]) == old_cells and
         all(pin(sha) for sha in parent["terminal_safe_fit_sha256"].values()), "incomplete_parent_fit_controls")
    need(set(prepared["paired_init_weight_sha256"]) == set(map(str, SEEDS)) and
         pin(prepared["ordered_assessment_teacher_null_sha256"]), "parent_pairing_commitment_changed")
    for seed in SEEDS:
        initial = prepared["paired_init_weight_sha256"][str(seed)]
        need(set(initial) == set(ARCHES) and all(pin(sha) for sha in initial.values()),
             "parent_initial_checkpoint_commitment_missing")
    validate_canary(canary)
    return prepared, parent, canary


def memory(peak):
    exact_fields(peak, {"allocated_bytes", "reserved_bytes"}, "wrong_allocator_telemetry")
    a, r = peak["allocated_bytes"], peak["reserved_bytes"]
    need(type(a) is type(r) is int and 0 < a <= r <= 4 * 1024 ** 3, "owner_allocator_limit")


def counters(counts, expected):
    need(type(counts) is dict and set(counts) <= REASONS and
         all(type(count) is int and count > 0 for count in counts.values()) and sum(counts.values()) == expected,
         "registered_update_reasons_or_exposure_changed")
    return Counter(counts)


def validate_canary(canary):
    need(canary["study"] == GENERATED_STUDY and canary["protocol_sha256"] == GENERATED_PROTOCOL and
         canary["E340_prepared_input_sha256"] == E340_PREPARED and canary["E349_stage_sha256"] == E349_STAGE and
         canary["runtime"] == RUNTIME and canary["generated_scope_only"] is True and
         canary["all_six_lanes_passed"] is True and canary["same_forward_scope_and_native_exact_gradient_fit_controls"] is True and
         canary["parent_checkpoint_or_held_access"] is False and
         positive(canary["application_wall_s"]) and canary["application_wall_s"] <= 480,
         "E363_physical_canary_not_admitted")
    memory(canary["peak"])
    needs = {f"{arch}/{arm}" for arch in ARCHES for arm in GENERATED_ARMS}
    need(set(canary["lanes"]) == needs, "E363_canary_lane_set_changed")
    for name, lane in canary["lanes"].items():
        updates = lane["updates"]
        need(type(updates) is int and updates == 48, "E363_canary_timed_update_count_changed")
        counts = counters(lane["reasons"], updates)
        wall = lane["wall_s"]
        projection = lane["projected_fit_s"]
        need(type(lane["matched_forward_and_prior_checks"]) is int and lane["matched_forward_and_prior_checks"] == 2 and
             type(lane["native_exact_adamw_steps"]) is int and
             lane["native_exact_adamw_steps"] == (2 if name.endswith("/" + NATIVE) else 0) and
             number(lane["active_fraction"]) and .2 <= lane["active_fraction"] == counts[ACTIVE] / updates and
             positive(wall) and positive(lane["device_s"]) and positive(projection) and projection <= 400 and
             abs(projection - (2 * wall * UPDATES / updates + 35)) <= 1e-10 and
             nonnegative(lane["max_applied_aux_norm_error"]),
             "E363_canary_engagement_timing_or_exactness_failed")


def proof_scope(probes):
    surfaces = probes["surfaces"]
    oracle = surfaces["oracle_teacher_features"]
    need(oracle["joint_r2"]["raw_identity"] == 1 and
         all(value >= .999 for value in pair(oracle["r2_by_block"]["joint_affine"], number)) and
         all(abs(value) <= 5e-8 for name in ("raw_unmodulated_scalars", "crossed_cue_features")
             for value in pair(surfaces[name]["r2_by_block"]["joint_affine"], number)),
         "affine_probe_registered_controls_failed")
    output = {}
    for name in ("raw_4", "normalized_4"):
        surface = surfaces[name]
        factors = surface["by_teacher_factor"]
        need(type(factors) is list and len(factors) == 2 and [f["mask"] for f in factors] == [3, 12],
             "probe_factor_order_changed")
        features = tuple(surface[key] for key in ("total_feature_energy", "assessment_feature_norm_mean",
                                                  "assessment_feature_norm_std"))
        need(all(nonnegative(item) for item in features), "invalid_feature_energy_or_norm")
        output[name] = {
            "total_feature_energy": features[0], "feature_norm_mean": features[1], "feature_norm_std": features[2],
            "raw_r2_by_factor": pair(surface["r2_by_block"]["raw_identity"], number),
            "joint_affine_r2_by_factor": pair(surface["r2_by_block"]["joint_affine"], number),
            "factor_geometry": [factor_geometry(f) for f in factors],
        }
    return output


def pair(items, validator):
    need(type(items) in (tuple, list) and len(items) == 2 and all(validator(item) for item in items),
         "invalid_two_factor_telemetry")
    return tuple(items)


def factor_geometry(factor):
    scalar = ("mask", "teacher_block_energy", "learner_walsh_block_energy",
              "matching_coordinate_frobenius", "other_coordinate_frobenius")
    need(all(nonnegative(factor[key]) for key in scalar), "invalid_factor_geometry")
    return {**{key: factor[key] for key in scalar},
            "raw_singular_values": pair(factor["raw_singular_values"], nonnegative),
            "calibration_whitened_singular_values": pair(factor["calibration_whitened_singular_values"], nonnegative)}


def causal_summary(causal):
    scores = causal["scores"]
    adapted = scores["adapted"]["late"]
    prior = scores["own_prior_only"]["late"]
    rep = causal["representation"]
    need(all(s["episodes"] == EPISODES and nonnegative(s["nmse"]) for s in (adapted, prior)) and
         number(rep["teacher_representation_r2"]), "causal_probe_late_scope_changed")
    coord = rep["teacher_coordinate_mean_square_error"]
    need(type(coord) is list and len(coord) == 4 and all(nonnegative(x) for x in coord),
         "causal_probe_coordinate_error_invalid")
    return {"adapted_late_nmse": adapted["nmse"], "own_prior_only_late_nmse": prior["nmse"],
            "raw_teacher_representation_r2": rep["teacher_representation_r2"],
            "raw_coordinate_mse_by_factor": [fsum(coord[:2]) / 2, fsum(coord[2:]) / 2]}


def validate_package(cells_path, prepared, parent, canary_sha):
    """Finish checking every directory and public terminal before reading any score file."""
    roster = {f"cell-{i:02d}" for i in range(len(CELLS))}
    need(cells_path.is_dir() and not cells_path.is_symlink() and {p.name for p in cells_path.iterdir()} == roster,
         "complete_exact_30_cell_directory_required")
    checked = {}
    for cell, (seed, arch, arm) in enumerate(CELLS):
        folder = cells_path / f"cell-{cell:02d}"
        need(folder.is_dir() and not folder.is_symlink() and
             {p.name for p in folder.iterdir()} == {TERM_NAME, SCORE_NAME}, "unexpected_cell_package_members")
        score = folder / SCORE_NAME
        need(score.is_file() and not score.is_symlink(), "invalid_private_score_file")
        term, terminal_sha = read_json(folder / TERM_NAME, max_bytes=250_000)
        exact_fields(term, TERM_FIELDS, "unexpected_terminal_schema")
        need(term["study"] == STUDY and term["protocol_sha256"] == PROTOCOL and term["status"] == "complete" and
             type(term["cell"]) is type(term["seed"]) is int and
             (term["cell"], term["seed"], term["architecture"], term["arm"]) == (cell, seed, arch, arm) and
             term["E340_preparation_sha256"] == E340_PREPARED and term["E340_development_sha256"] == E340_DEVELOPMENT and
             term["E360_generated_receipt_sha256"] == canary_sha and term["runtime"] == RUNTIME and
             term["earlier_checkpoint_weights_or_held_opened"] is False and pin(term["private_score_sha256"]) and
             type(term["fit_updates"]) is type(term["parameters"]) is int and term["fit_updates"] == UPDATES and
             term["parameters"] == PARAMETERS[arch], "unmatched_terminal_cell_scope_or_parent")
        memory(term["allocator_peak"])
        need(positive(term["application_wall_s"]) and term["application_wall_s"] <= 480 and
             positive(term["probe_wall_s"]) and positive(term["probe_cuda_s"]), "terminal_clock_or_budget_failed")
        decisions = counters(term["arm_update_decisions"], UPDATES)
        need(number(term["active_update_fraction"]) and term["active_update_fraction"] == decisions[ACTIVE] / UPDATES and
             all(nonnegative(term[key]) for key in ("mean_off_diagonal_output_grad_norm",
                 "mean_parameter_separation_ratio", "max_applied_auxiliary_norm_relative_error")) and
             (arm != NATIVE or term["max_applied_auxiliary_norm_relative_error"] == 0),
             "invalid_update_engagement_or_geometry")
        prior = parent["matched_fit_telemetry_aggregate"][f"{seed}/{arch}/{NATIVE}"]
        parity = {str(age): True for age in (AGES if arm == NATIVE else (0,))}
        need(type(term["native_control_exact_ages"]) is dict and
             set(term["native_control_exact_ages"]) == set(parity) and
             all(flag is True for flag in term["native_control_exact_ages"].values()) and
             set(term["ages"]) == set(map(str, AGES)), "terminal_checkpoint_parity_scope_changed")
        ages, age_counts, last = {}, Counter(), 0
        for age in AGES:
            record = term["ages"][str(age)]
            need(pin(record["weight_tensor_sha256"]) and positive(record["causal_wall_s"]) and
                 positive(record["causal_event_s"]), "terminal_checkpoint_or_causal_clock_changed")
            count = counters(record["segment_counters"], age - last)
            age_counts.update(count)
            old = prior["ages"][str(age)]
            if str(age) in parity:
                need(record["weight_tensor_sha256"] == old["new_checkpoint"]["tensor_sha256"],
                     "native_or_initial_checkpoint_differs_from_parent")
            if age == 0:
                need(record["weight_tensor_sha256"] == prepared["paired_init_weight_sha256"][str(seed)][arch],
                     "paired_initial_weights_differ_from_prepared")
            if arm == NATIVE:
                need(record["causal_development"] == old["causal_development"], "native_causal_result_differs_from_parent")
            ages[str(age)] = {**causal_summary(record["causal_development"]),
                             "causal_wall_s": record["causal_wall_s"], "causal_cuda_s": record["causal_event_s"],
                             "segment_counters": dict(count), "weight_tensor_sha256": record["weight_tensor_sha256"]}
            last = age
        need(age_counts == decisions, "terminal_counters_disagree_with_segments")
        timing = term["fit_timing"]
        segments = list(zip(AGES[:-1], AGES[1:]))
        need(type(timing) is list and len(timing) == len(segments), "unregistered_fit_clock_segments")
        for record, (start, end) in zip(timing, segments):
            exact_fields(record, {"first_update", "last_exclusive", "wall_s", "event_s"}, "unregistered_fit_clock_fields")
            need((record["first_update"], record["last_exclusive"]) == (start, end) and
                 positive(record["wall_s"]) and positive(record["event_s"]), "invalid_fit_clock_segment")
        probes = term["distinct_prefix_causal_probe"]
        if arm == NATIVE:
            need(probes == prior["new_E337_affine_probe"], "native_affine_probe_differs_from_parent")
        geometry = proof_scope(probes)
        safe = {key: term[key] for key in ("parameters", "fit_updates", "active_update_fraction",
                "arm_update_decisions", "mean_off_diagonal_output_grad_norm", "mean_parameter_separation_ratio",
                "max_applied_auxiliary_norm_relative_error", "fit_timing", "probe_wall_s", "probe_cuda_s",
                "allocator_peak", "application_wall_s", "native_control_exact_ages")}
        safe.update(ages=ages, final_geometry=geometry, terminal_sha256=terminal_sha)
        checked[(seed, arch, arm)] = (cell, score, term["private_score_sha256"], safe)
    return checked


def matrix(items, length):
    need(type(items) is list and len(items) == length, "wrong_ordered_matrix_length")
    return tuple(pair(row, nonnegative) for row in items)


def denominator_hash(denoms):
    return digest(b"".join(pack("<2d", *row) for row in denoms))


def reduce_package(checked, prepared):
    scores, denominators = {}, None
    for key, (index, score, sha, safe) in checked.items():
        row, _ = read_json(score, expected=sha, max_bytes=80_000)
        exact_fields(row, {"study", "cell", ERR, NULL, LATE}, "wrong_private_score_schema")
        need(row["study"] == STUDY and type(row["cell"]) is int and row["cell"] == index, "wrong_private_score_cell")
        denoms = matrix(row[NULL], GROUPS)
        need(denominator_hash(denoms) == prepared["ordered_assessment_teacher_null_sha256"],
             "private_teacher_null_changed_or_reordered")
        if denominators is None:
            denominators = denoms
        need(denoms == denominators, "different_ordered_teacher_null_across_cells")
        errs = matrix(row[ERR], GROUPS)
        late = row[LATE]
        need(type(late) is list and len(late) == EPISODES and all(nonnegative(v) for v in late), "wrong_causal_episode_array")
        base = tuple(fsum(row[b] for row in denoms) for b in (0, 1))
        need(all(value > 0 for value in base), "vanished_teacher_factor")
        r2 = tuple(1 - fsum(row[b] for row in errs) / base[b] for b in (0, 1))
        saved = safe["final_geometry"]["normalized_4"]["joint_affine_r2_by_factor"]
        need(all(abs(a - b) <= 2e-12 for a, b in zip(r2, saved)) and
             abs(fsum(late) / EPISODES - safe["ages"]["1536"]["adapted_late_nmse"]) <= 2e-12,
             "private_score_does_not_recreate_terminal_aggregate")
        scores[key] = (errs, tuple(late))
    return scores, denominators


def percentile(values, fraction):
    ordered = sorted(values)
    location = (len(ordered) - 1) * fraction
    left = int(location)
    right = min(left + 1, len(ordered) - 1)
    remainder = location - left
    return (1 - remainder) * ordered[left] + remainder * ordered[right]


def weights(size, draws, seed):
    rng = Random(seed)
    for _ in range(draws):
        yield tuple(sorted(Counter(rng.randrange(size) for _ in range(size)).items()))


def block_r2(errors, denoms, draw):
    base = tuple(fsum(denoms[index][b] * multiplicity for index, multiplicity in draw) for b in (0, 1))
    need(all(value > 0 for value in base), "weighted_teacher_null_block_energy_vanished")
    return {key: tuple(1 - fsum(rows[index][b] * multiplicity for index, multiplicity in draw) / base[b]
                       for b in (0, 1))
            for key, rows in errors.items()}


def differences(point, comparator):
    return {seed: min(point[(seed, BLOCKED)]) - min(point[(seed, comparator)]) for seed in SEEDS}


def reduce_architecture(errors, denom, causal, draws=RESAMPLES):
    comparators = (NATIVE, AMPLIFIED)
    full = tuple((i, 1) for i in range(GROUPS))
    observed = block_r2(errors, denom, full)
    distribution = {label: [] for label in comparators}
    for draw in weights(GROUPS, draws, GROUP_BOOTSTRAP):
        estimate = block_r2(errors, denom, draw)
        for label in comparators:
            distribution[label].append(fsum(differences(estimate, label).values()) / len(SEEDS))

    tests, favorable_seeds = {}, {}
    for label in comparators:
        gains = differences(observed, label)
        mean = fsum(gains.values()) / len(SEEDS)
        lower, upper = (percentile(distribution[label], fraction) for fraction in (.025, .975))
        favorable = {seed for seed, gain in gains.items() if gain > 0}
        favorable_seeds[label] = favorable
        tests[label] = {
            "decreased_minus_comparator_mean_gain": mean,
            "conditional_fixed_seed_paired_interval_95": [lower, upper],
            "paired_seed_gains": {str(seed): gain for seed, gain in gains.items()},
            "positive_seed_count": len(favorable),
            "passes": mean >= GAIN and lower > 0 and len(favorable) >= FAVORABLE,
        }
    competent = {seed for seed in SEEDS if min(observed[(seed, BLOCKED)]) >= BOTH_FACTORS}
    overlap = competent.intersection(*favorable_seeds.values())
    episode_delta = tuple(fsum(causal[(seed, BLOCKED)][i] - causal[(seed, NATIVE)][i]
                               for seed in SEEDS) / len(SEEDS) for i in range(EPISODES))
    causal_distribution = [fsum(episode_delta[i] * multiplicity for i, multiplicity in draw) / EPISODES
                           for draw in weights(EPISODES, draws, EPISODE_BOOTSTRAP)]
    upper = percentile(causal_distribution, .95)
    causal_pass = upper <= CAUSAL_MARGIN
    group_energy = tuple(fsum(row[b] for row in denom) for b in (0, 1))
    absolute = {}
    for arm in ARMS:
        absolute[arm] = {}
        for seed in SEEDS:
            fit = (seed, arm)
            absolute[arm][str(seed)] = {
                "factor_r2": observed[fit],
                "factor_sse": tuple(fsum(row[b] for row in errors[fit]) for b in (0, 1)),
                "factor_error_over_teacher_null": tuple(1 - value for value in observed[fit]),
                "late_nmse": fsum(causal[fit]) / EPISODES,
            }
    return {
        "decreased_cross_gradient_comparisons": tests,
        "absolute_by_arm_and_seed": absolute, "teacher_null_sse_by_factor": group_energy,
        "both_factors_competent_decreased_seed_count": len(competent),
        "same_seed_positive_both_and_competent_count": len(overlap),
        "same_seed_positive_both_and_competent": sorted(overlap),
        "causal_late_nmse": {"decreased_minus_native_mean": fsum(episode_delta) / EPISODES,
                             "one_sided_upper_95": upper, "margin": CAUSAL_MARGIN, "passes": causal_pass,
                             "scope": "paired whole episode, fixed training seeds"},
        "passes_development_only": all(test["passes"] for test in tests.values()) and
                                    len(overlap) >= FAVORABLE and causal_pass,
    }


def authenticate_local_stage(here, expected):
    required = {"PROSPECTIVE_E363.md", "reduce_e363.py", "fixture_reduce_e363.py", "e363_reduce.sbatch", "HANDOFF_REDUCER_E363.md"}
    manifest = here / "E363_REDUCER.sha256"
    need(manifest.is_file() and not manifest.is_symlink(), "reducer_manifest_missing")
    raw = manifest.read_bytes()
    need(digest(raw) == expected, "reducer_manifest_pin_changed")
    members = set()
    for line in raw.decode("ascii").splitlines():
        checked, name = line.split(maxsplit=1)
        need(pin(checked) and name in required and name not in members, "reducer_manifest_members_changed")
        member = here / name
        need(member.is_file() and not member.is_symlink() and digest(member.read_bytes()) == checked,
             "reducer_manifest_member_bytes_changed")
        members.add(name)
    need(members == required, "reducer_manifest_incomplete")


def run(args):
    need(pin(args.canary_sha256) and pin(args.reducer_manifest_sha256), "invalid_requested_receipt_pin")
    here = Path(__file__).resolve().parent
    authenticate_local_stage(here, args.reducer_manifest_sha256)
    need(digest((here / "PROSPECTIVE_E363.md").read_bytes()) == PROTOCOL, "frozen_E363_protocol_changed")
    prepared, parent, _ = frozen_inputs(args.prepared, args.parent_development, args.canary, args.canary_sha256)
    terminals = validate_package(args.cells, prepared, parent, args.canary_sha256)
    scores, denom = reduce_package(terminals, prepared)
    summaries = {}
    for arch in ARCHES:
        errors = {(seed, arm): scores[(seed, arch, arm)][0] for seed in SEEDS for arm in ARMS}
        causal = {(seed, arm): scores[(seed, arch, arm)][1] for seed in SEEDS for arm in ARMS}
        summary = reduce_architecture(errors, denom, causal)
        scopes = [term[-1] for (_, a, _),term in terminals.items() if a == arch]
        edited = [term[-1] for (_, a, arm),term in terminals.items() if a == arch and arm != NATIVE]
        engagement = min(row["active_update_fraction"] for row in edited)
        norm_mismatches = sum(row["arm_update_decisions"].get("actual_norm_mismatch",0) for row in scopes)
        summary["minimum_engagement_across_ten_edited_trajectories"] = engagement
        summary["actual_norm_mismatch_steps_across_fifteen_trajectories"] = norm_mismatches
        summary["passes_engagement_and_native_norm_readback"] = engagement >= .2 and norm_mismatches == 0
        summary["passes_development_only"] &= summary["passes_engagement_and_native_norm_readback"]
        summaries[arch] = summary
    result = {
        "study": STUDY, "status": "complete", "protocol_sha256": PROTOCOL,
        "reducer_manifest_sha256": args.reducer_manifest_sha256, "E340_preparation_sha256": E340_PREPARED,
        "E340_development_sha256": E340_DEVELOPMENT, "E360_generated_receipt_sha256": args.canary_sha256,
        "all_30_terminals_authenticated_before_private_scores_opened": True,
        "assessment_groups": GROUPS, "probe_calibration_groups": CALIBRATION, "causal_episodes": EPISODES,
        "bootstrap": {"draws": RESAMPLES, "assessment_seed": GROUP_BOOTSTRAP, "causal_seed": EPISODE_BOOTSTRAP,
                      "scope": "paired whole assessment family or episode, conditional on fixed training seeds"},
        "thresholds": {"primary_practical_gain": GAIN, "paired_interval_lower_strictly_positive": True,
                       "same_seed_min": FAVORABLE, "both_factors_r2_min": BOTH_FACTORS, "causal_margin": CAUSAL_MARGIN},
        "prespecified_by_architecture": summaries,
        "both_architectures_pass_development_only": all(x["passes_development_only"] for x in summaries.values()),
        "matched_fit_telemetry_aggregate": {f"{seed}/{arch}/{arm}": row[-1]
                                           for (seed, arch, arm), row in terminals.items()},
        "confirmatory_role_generated": False, "all_parent_held_roles_remain_closed": True,
        "private_development_rows_exported": False,
    }
    need(finite_tree(result), "nonfinite_computed_development_aggregate")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("parent-development", "prepared", "canary", "cells", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("canary-sha256", "reducer-manifest-sha256"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    cells = args.cells.resolve()
    need(cells not in args.output.resolve().parents, "safe_output_must_be_outside_fit_package")
    report = run(args)
    with args.output.open("xb") as file:
        file.write(json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n")
        file.flush()
        os.fsync(file.fileno())
    print(digest(args.output.read_bytes()))


if __name__ == "__main__":
    main()
