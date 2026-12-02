"""Authenticate two generated E386 L4 terminals and publish paired summaries only."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from math import fsum, isfinite
import json
from pathlib import Path
from random import Random
import re

STUDY = "kam-e386-cloned-post-adam-constrained-step-v1"
STAGE = "aa6fd3feef558923be2f567cd02a1ecc39470fa3beead4b6c23a7e5ab966cecb"
PROTOCOL = "376194a45a8eeb2f2dd03c0186ee29efdae2988d4c1119458236dd813bc96230"
E374 = "090dcc3652198f116b293d98ce5e1d6ba9248db9a7215d1273a20fd5ba4eaa77"
E376 = "f6bde1cd24a914bfa22ee5fc07bbe21812e2e1d56672254966e39e1f94f4c3d3"
RUNTIME = {
    "cuda": "12.8", "device": "cuda", "gpu": "NVIDIA L4", "optimizer_graph_captured": False,
    "precision": "deterministic FP32 TF32 off", "sdpa_flash_enabled": True, "torch": "2.8.0+cu128",
}
ARCHES = ("K4-adaptive", "T1-adaptive")
SEEDS = (386031, 386047, 386059, 386063, 386087)
ARMS = ("stock", "projected", "norm_only", "chord_sham")
STOCK, PROJECTED, NORM, SHAM = ARMS
CONTROLS = (NORM, SHAM)
ELIGIBLE = ("first-only", "second-only", "both-active")
REASONS = (*ELIGIBLE, "zero-direction", "cosine-outside-range", "stock-already-feasible",
           "correction-over-half-step", "no-chord-sham-direction")
SAMPLES = 8
PROBE_EPISODES = 144
MARGIN = -.020
GEOM_TOL = .003
HARM = .0002
RESAMPLES = 4096
BOOTSTRAP_SEED = 386271
MAX_BYTES = 2 * 1024**2
HEX = re.compile(r"[0-9a-f]{64}\Z")

TERMINAL_FIELDS = {
    "study", "stage_manifest_sha256", "protocol_sha256", "E374_generated_sha256", "E376_sha256",
    "architecture", "runtime", "all_fixed_sample_states_completed", "analysis_by_seed",
    "fresh_probe_tape_sha256", "generated_probe_episodes", "all_token_sources_distinct",
    "allocator", "application_s", "no_parent_fitted_checkpoints_native_or_held_inputs_read",
}
SEED_FIELDS = {"exact_native_optimizer_state_checks", "source_tape_sha256",
               "eligibility_scope_counts", "qualified_snapshots"}
SNAP_FIELDS = {"sample", "active_set", "gradient_correlation", "signs_and_geometry",
               "fresh_objective_changes", "strict_both_factors_improve"}
GEOM_FIELDS = {"normal_signed_displacements_over_stock_step", "relative_endpoint_error",
               "relative_endpoint_norm", "relative_chord_from_stock"}
NORMALS = "normal_signed_displacements_over_stock_step"
NORM_FIELD = "relative_endpoint_norm"
CHORD = "relative_chord_from_stock"
ERROR = "relative_endpoint_error"
FLAGS = "strict_both_factors_improve"
CHANGES = "fresh_objective_changes"
GEOMETRY = "signs_and_geometry"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_fields(value, keys, reason):
    need(isinstance(value, dict) and value.keys() == set(keys), reason)


def pin(value):
    need(isinstance(value, str) and HEX.fullmatch(value), "invalid SHA256")
    return value


def unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        need(key not in value, "duplicate JSON object key")
        value[key] = item
    return value


def invalid_constant(_):
    raise ValueError("nonfinite JSON constant")


def read_pinned(path, expected):
    expected = pin(expected)
    need(not path.is_symlink() and path.is_file(), "missing, nonregular or symlink input")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    need(0 < len(data) <= MAX_BYTES, "input byte cap")
    need(sha256(data).hexdigest() == expected, "input SHA256 mismatch")
    return json.loads(data, object_pairs_hook=unique_pairs, parse_constant=invalid_constant)


def number(value):
    need(type(value) in (int, float) and isfinite(value), "nonfinite or nonnumeric scalar")
    return value


def vector(value, size):
    need(isinstance(value, list) and len(value) == size, "wrong numeric vector")
    return tuple(map(number, value))


def integer(value, expected):
    return type(value) is int and value == expected


def validate_snapshot(row):
    validate_fields(row, SNAP_FIELDS, "unexpected eligible snapshot fields")
    need(type(row["sample"]) is int and 0 <= row["sample"] < SAMPLES, "wrong candidate state")
    need(row["active_set"] in ELIGIBLE, "unexpected eligible active set")
    need(abs(number(row["gradient_correlation"])) < .95, "eligible cosine outside range")
    for field in (GEOMETRY, CHANGES, FLAGS):
        validate_fields(row[field], ARMS, "unpaired counterfactual arms")
    geom = row[GEOMETRY]
    for arm in ARMS:
        validate_fields(geom[arm], GEOM_FIELDS, "unexpected stored geometry fields")
        vector(geom[arm][NORMALS], 2)
        for name in (ERROR, NORM_FIELD, CHORD):
            need(number(geom[arm][name]) >= 0, "negative recorded magnitude")
        f0, f1, _ = vector(row[CHANGES][arm], 3)
        need(row[FLAGS][arm] is (f0 < 0 and f1 < 0), "incorrect strict joint-fresh sign")
    projected = geom[PROJECTED]
    need(max(projected[NORMALS]) <= MARGIN, "rounded projected margin failed")
    need(all(abs(geom[arm][NORM_FIELD] - projected[NORM_FIELD]) <= GEOM_TOL
             for arm in CONTROLS), "rounded control norm match failed")
    need(abs(geom[SHAM][CHORD] - projected[CHORD]) <= GEOM_TOL, "rounded sham chord match failed")


def validate_terminal(terminal, expected_arch):
    validate_fields(terminal, TERMINAL_FIELDS, "unexpected complete terminal fields")
    need(terminal["study"] == STUDY and terminal["architecture"] == expected_arch
         and terminal["stage_manifest_sha256"] == STAGE and terminal["protocol_sha256"] == PROTOCOL
         and terminal["E374_generated_sha256"] == E374 and terminal["E376_sha256"] == E376,
         "study, architecture or stage provenance mismatch")
    need(terminal["runtime"] == RUNTIME
         and terminal["runtime"]["optimizer_graph_captured"] is False
         and terminal["runtime"]["sdpa_flash_enabled"] is True, "wrong physical runtime")
    for flag in ("all_fixed_sample_states_completed", "all_token_sources_distinct",
                 "no_parent_fitted_checkpoints_native_or_held_inputs_read"):
        need(terminal[flag] is True, "missing completion or source-role attestation")
    need(integer(terminal["generated_probe_episodes"], PROBE_EPISODES), "wrong fresh probe count")
    need(0 < number(terminal["application_s"]) <= 420, "application cap exceeded")
    validate_fields(terminal["allocator"], ("allocated_bytes", "reserved_bytes"), "wrong allocator fields")
    allocated, reserved = (terminal["allocator"][key] for key in ("allocated_bytes", "reserved_bytes"))
    need(type(allocated) is type(reserved) is int and 0 < allocated <= reserved <= 4 * 1024**3,
         "allocator cap exceeded")

    tape = pin(terminal["fresh_probe_tape_sha256"])
    by_seed = terminal["analysis_by_seed"]
    validate_fields(by_seed, map(str, SEEDS), "exact five seed roster required")
    source = {}
    for seed in map(str, SEEDS):
        record = by_seed[seed]
        validate_fields(record, SEED_FIELDS, "unexpected seed fields")
        need(integer(record["exact_native_optimizer_state_checks"], SAMPLES),
             "wrong stock model/optimizer parity census")
        source[seed] = pin(record["source_tape_sha256"])
        reasons = record["eligibility_scope_counts"]
        need(isinstance(reasons, dict) and reasons.keys() <= set(REASONS)
             and all(type(n) is int and n > 0 for n in reasons.values())
             and sum(reasons.values()) == SAMPLES, "wrong exhaustive geometry census")
        states = record["qualified_snapshots"]
        need(isinstance(states, list) and len(states) == sum(reasons.get(k, 0) for k in ELIGIBLE),
             "eligible rows/census mismatch")
        for row in states:
            validate_snapshot(row)
        indices = [row["sample"] for row in states]
        need(indices == sorted(set(indices)), "duplicated or reordered eligible candidate states")
        observed = Counter(row["active_set"] for row in states)
        need(all(observed[key] == reasons.get(key, 0) for key in ELIGIBLE),
             "eligible branch/census mismatch")
    need(len(set(source.values()) | {tape}) == len(SEEDS) + 1, "overlapping generated tape seals")
    return by_seed, source, tape


def quantile(draws, p):
    ordered = sorted(draws)
    index = p * (len(ordered) - 1)
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (index - lo) * (ordered[hi] - ordered[lo])


def mean(values):
    return fsum(values) / len(values)


def reweight(groups, index):
    return mean([mean([state[index] for state in group]) for group in groups])


def paired_decisions(groups):
    # Each state is a row of paired treatment-control outcomes from a single anchor.
    if any(not group for group in groups):
        return {}, {}, 0
    exact = lambda j, group: Fraction(sum(row[j] for row in group), len(group))
    per_seed = [[exact(j, group) for group in groups] for j in range(len(CONTROLS))]
    point = [sum(values) / len(SEEDS) for values in per_seed]
    harm_per_seed = [mean([row[-1] for row in group]) for group in groups]
    draws = [[], [], []]
    rng = Random(BOOTSTRAP_SEED)
    for _ in range(RESAMPLES):
        chosen = [[group[rng.randrange(len(group))] for _ in group] for group in groups]
        for index, column in enumerate(draws):
            column.append(reweight(chosen, index))
    contrasts = {}
    for control, delta, by_seed, distribution in zip(CONTROLS, point, per_seed, draws[:2], strict=True):
        interval = [quantile(distribution, .025), quantile(distribution, .975)]
        signs = sum(x > 0 for x in by_seed)
        contrasts[control] = {
            "projected_minus_control_fraction": float(delta),
            "paired_two_sided_95_interval": interval,
            "per_seed_paired_differences": dict(zip(map(str, SEEDS), map(float, by_seed), strict=True)),
            "strictly_favorable_seed_count": signs,
            "point_at_least_0_10": delta >= Fraction(1, 10),
            "lower_strictly_above_zero": interval[0] > 0,
            "at_least_four_favorable_seeds": signs >= 4,
            "passes": delta >= Fraction(1, 10) and interval[0] > 0 and signs >= 4,
        }
    harm_upper = quantile(draws[-1], .95)
    harm = {
        "projected_minus_stock_late_nmse": mean(harm_per_seed),
        "one_sided_95_upper": harm_upper,
        "per_seed_paired_differences": dict(zip(map(str, SEEDS), harm_per_seed, strict=True)),
        "upper_at_most_0_0002": harm_upper <= HARM,
    }
    return contrasts, harm, RESAMPLES


def signs(values):
    return {"negative": sum(value < 0 for value in values), "zero": sum(value == 0 for value in values),
            "positive": sum(value > 0 for value in values)}


def scope(by_seed):
    seed_ids = list(map(str, SEEDS))
    cohort = [by_seed[seed]["qualified_snapshots"] for seed in seed_ids]
    all_rows = [row for states in cohort for row in states]
    count = len(all_rows)
    enough_states = 10 * count >= 3 * len(SEEDS) * SAMPLES
    enough_in_each_seed = all(len(states) >= 2 for states in cohort)
    reasons = Counter()
    for seed in seed_ids:
        reasons.update(by_seed[seed]["eligibility_scope_counts"])
    paired = [[tuple(int(row[FLAGS][PROJECTED]) - int(row[FLAGS][control]) for control in CONTROLS)
               + (row[CHANGES][PROJECTED][2] - row[CHANGES][STOCK][2],) for row in states] for states in cohort]
    contrasts, harm, bootstrap_n = paired_decisions(paired)

    controls = {}
    all_have_states = all(cohort)
    for arm in ARMS:
        normal_dots = [row[GEOMETRY][arm][NORMALS] for row in all_rows]
        arm_geometry = [row[GEOMETRY][arm] for row in all_rows]
        by_column = [[tuple(row[CHANGES][arm]) for row in states] for states in cohort]
        fresh_counts = [sum(row[FLAGS][arm] for row in states) for states in cohort]
        controls[arm] = {
            "normal_1_sign_counts": signs([row[0] for row in normal_dots]),
            "normal_2_sign_counts": signs([row[1] for row in normal_dots]),
            "both_actual_normals_negative": sum(max(row) < 0 for row in normal_dots),
            "both_actual_normals_at_or_below_minus_0_020": sum(max(row) <= MARGIN for row in normal_dots),
            "max_relative_stored_endpoint_error": max((row[ERROR] for row in arm_geometry), default=None),
            "relative_stored_endpoint_norm_range": [
                min(row[NORM_FIELD] for row in arm_geometry), max(row[NORM_FIELD] for row in arm_geometry)
            ] if arm_geometry else None,
            "relative_stored_chord_range": [
                min(row[CHORD] for row in arm_geometry), max(row[CHORD] for row in arm_geometry)
            ] if arm_geometry else None,
            "strict_both_fresh_improvement_count": sum(fresh_counts),
            "per_seed_strict_both_fresh_improvement_counts": dict(zip(seed_ids, fresh_counts, strict=True)),
            "equal_seed_strict_both_fresh_improvement_fraction": mean(
                [n / len(states) for n, states in zip(fresh_counts, cohort, strict=True)]
            ) if all_have_states else None,
            "equal_seed_mean_fresh_changes_factor1_factor2_late_nmse": [
                reweight(by_column, index) for index in range(3)
            ] if all_have_states else None,
        }

    return {
        "candidate_states": len(SEEDS) * SAMPLES,
        "eligible_states": count,
        "eligible_fraction": count / (len(SEEDS) * SAMPLES),
        "eligible_at_least_30_percent": enough_states,
        "at_least_two_eligible_in_every_seed": enough_in_each_seed,
        "eligibility_gate": enough_states and enough_in_each_seed,
        "eligible_per_seed": dict(zip(seed_ids, map(len, cohort), strict=True)),
        "geometry_counts_all_candidate_states": {key: reasons[key] for key in REASONS},
        "exact_stock_model_optimizer_checks": sum(by_seed[key]["exact_native_optimizer_state_checks"] for key in seed_ids),
        "max_rounded_norm_match_error": max(
            (abs(row[GEOMETRY][arm][NORM_FIELD] - row[GEOMETRY][PROJECTED][NORM_FIELD])
             for row in all_rows for arm in CONTROLS), default=None
        ),
        "max_rounded_sham_chord_match_error": max(
            (abs(row[GEOMETRY][SHAM][CHORD] - row[GEOMETRY][PROJECTED][CHORD]) for row in all_rows), default=None
        ),
        "arms": controls,
        "completed_bootstrap_resamples": bootstrap_n,
        "dual_fresh_improvement_contrasts": contrasts or None,
        "late_nmse_harm": harm or None,
        "mechanism_gate": (enough_states and enough_in_each_seed and bool(contrasts)
                           and all(contrast["passes"] for contrast in contrasts.values())
                           and harm["upper_at_most_0_0002"]),
    }


def reduce(k4, t1, terminal_pins):
    validate_fields(terminal_pins, ARCHES, "wrong input terminal pin map")
    for digest in terminal_pins.values():
        pin(digest)
    terminals = (k4, t1)
    first, second = [validate_terminal(row, arch) for row, arch in zip(terminals, ARCHES, strict=True)]
    need(first[1:] == second[1:], "architecture pairing changed a generated tape")
    summaries = {arch: scope(validated[0]) for arch, validated in zip(ARCHES, (first, second), strict=True)}
    return {
        "study": STUDY, "protocol_sha256": PROTOCOL, "stage_manifest_sha256": STAGE,
        "E374_generated_sha256": E374, "E376_sha256": E376,
        "terminal_sha256_by_architecture": terminal_pins,
        "generated_current_tape_sha256_by_seed": first[1], "generated_fresh_tape_sha256": first[2],
        "generated_probe_episodes": PROBE_EPISODES, "seed_roster": list(SEEDS), "runtime": RUNTIME,
        "bootstrap": {"registered_resamples": RESAMPLES, "random_seed": BOOTSTRAP_SEED,
                      "unit": "eligible shared whole candidate state within each fixed seed",
                      "point_weighting": "equal fixed seed weights",
                      "interval": "linear percentile with common draws across each architecture's controls"},
        "resource_receipts_by_architecture": {
            arch: {name: row[name] for name in ("allocator", "application_s")}
            for arch, row in zip(ARCHES, terminals, strict=True)
        },
        "all_qualified_states_pass_registered_stored_rounding_tolerances": True,
        "summaries": summaries,
        "both_architectures_pass_mechanism_gate": all(row["mechanism_gate"] for row in summaries.values()),
    }


def encode(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("k4-terminal", "t1-terminal", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("k4-sha256", "t1-sha256"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    k4 = read_pinned(args.k4_terminal, args.k4_sha256)
    t1 = read_pinned(args.t1_terminal, args.t1_sha256)
    result = reduce(k4, t1, dict(zip(ARCHES, (args.k4_sha256, args.t1_sha256), strict=True)))
    data = encode(result)
    with args.output.open("xb") as stream:
        stream.write(data)
    print(sha256(data).hexdigest())


if __name__ == "__main__":
    main()
