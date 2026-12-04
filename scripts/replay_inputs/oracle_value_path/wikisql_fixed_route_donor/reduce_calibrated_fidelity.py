"""Combine only sealed safe receipts for calibrated WikiSQL donor-control fidelity."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


STUDY = "kam-wikisql-development-fixed-route-calibrated-fidelity-owner-grade-v1"
WORKER_STUDY = "kam-wikisql-development-fixed-route-calibrated-fidelity-v1"
V1_STUDY = "kam-wikisql-development-fixed-route-donor-owner-grade-v1"
PROTOCOL_PIN = "b685177fb70d5230f059ad9afefd9538a46dbe716ef6f6250ae2329758e4a218"
ORIGINAL_PROTOCOL_PIN = "a713c98fbcebe0c0fd32fe270c892f26d462c9109a0f41f8904af14f9079edfd"
TECHNICAL_STOP_PIN = "9fd2787e7b1ea8161f0f69b9fda310c488cd076f73e17285ec70c478f0599694"
CANARY_PIN = "2a755e7b0965a9b5f054f5237ab9e3c89575327a55786a10253b2eef233c0859"
CALIBRATOR_PIN = "cc6d0bdb1b323efda7c1c0072f419d7ab8edbc36191f509ca5d99f9c7aee39d2"
ORIGINAL_RUNNER_PIN = "ac3872c8707b1dd246de2e94fbb818563fd21e9d32ac3770300b698a5240221b"
CORE_PIN = "24605b9adc9e4d5df966efdca58f21b1bdf6b2ce8a6a7d1e1a7171c8becbfe91"
WIRE_PIN = "8b9edde1d9a91fd39af743a9fa4e55d1b0b7f71f093bae09d48246ac5ae644fe"
SEEDS, LAYERS, WORLDS, MIRRORS = (731201, 731211, 731221), tuple(range(8, 16)), 3, 2
METHODS = ("zero", "parallel", "ideal", "bisected", "finer", "sparse", "coordinate", "relocated", "failed")
ROTATIONS = METHODS[2:-1]
FALLBACKS = ("finer", "sparse", "coordinate", "relocated", "failed")
SUPPORT = ("donor_changed_coordinates", "sham_changed_coordinates", "shared_changed_coordinates")
NORMS = ("dose_relative_error", "result_relative_error")
DIRECTIONS = ("abs_tangential_cosine", "radial_error_over_dose", "tangential_norm_ratio")
COUNTS = ("receiver_rows", "nonzero_rows", "zero_rows", "parallel_rows", "failed_rows", "rotatable_rows",
          "dose_matched_rows", "result_norm_matched_rows", "both_norms_matched_rows", "direction_eligible_rows",
          "distinct_from_donor_rows", "tangential_cosine_matched_rows", "radial_error_matched_rows",
          "tangential_norm_matched_rows", "direction_matched_rows")
RATE_KEYS = ("both_norms_matched_rows", "rotatable_rows", "direction_matched_rows")
ORIGIN = ("geometry_manifest_sha256", "overlay_manifest_sha256", "development_receipt_sha256", "held_band_receipt_sha256")
BY_SEED = ("archived_worker_tape_sha256", "adapter_sha256", "source_checkpoint_sha256")
NATIVE_CHECKS = dict.fromkeys(("archive_stock_words_exact", "stock_logits_exact", "self_logits_exact",
                              "donor_values_equal_by_mirror", "outside_receiver_words_exact", "recipient_sender_values_exact"), True)
V1_CHECKS = (set(NATIVE_CHECKS) - {"archive_stock_words_exact"}) | {"archive_stock_margins_exact"}
THRESHOLDS = {"minimum_pooled_both_norms_fraction": .99, "minimum_pooled_rotatable_fraction": .95,
              "relative_norm_tolerance": .01, "maximum_absolute_tangential_cosine": .10,
              "maximum_radial_error_over_dose": .05, "tangential_norm_ratio": [.80, 1.20]}
SUMMARY_FIELDS = {"counts", "rates_over_nonzero_rows", "method_strata", "eligible_components", "stock_components",
                  "ordered_off_diagonal_cells"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_pin(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def is_job(value):
    return type(value) is str and re.fullmatch(r"[1-9][0-9]*", value) is not None


def read_pinned(path, pin):
    require(path.is_file() and not path.is_symlink(), "a safe receipt input must be a regular file")
    raw = path.read_bytes()
    require(is_pin(pin) and sha256(raw).hexdigest() == pin, "safe receipt SHA-256 does not match its independent commitment")
    return raw


def strict_json(raw):
    def fields(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "safe receipt contains duplicate JSON fields")
        return result

    def reject_number(value):
        raise ValueError(f"safe receipt contains a nonfinite JSON literal: {value}")

    return json.loads(raw, object_pairs_hook=fields, parse_constant=reject_number)


def receipt_name(seed):
    return f"fixed-route-calibrated-fidelity-{seed}.safe.json"


def read_manifest(path, pin):
    names = {receipt_name(seed) for seed in SEEDS}
    entries = {}
    for line in read_pinned(path, pin).decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        require(match is not None and match[2] in names and match[2] not in entries,
                "calibrated manifest contains a malformed, repeated, or unregistered file")
        entries[match[2]] = match[1]
    require(set(entries) == names and len(set(entries.values())) == len(names),
            "exactly three distinct full fit receipts are required")
    return entries


def original_stop(path):
    receipt = strict_json(read_pinned(path, TECHNICAL_STOP_PIN))
    original_flags = receipt["native_exact_flags_attested_by_worker"]
    require(receipt["study"] == V1_STUDY and receipt["protocol_sha256"] == ORIGINAL_PROTOCOL_PIN
            and receipt["decision"]["status"] == "technical_fidelity_failed" and receipt["decision"]["evaluated"] is False
            and receipt["fidelity"]["passed"] is False and receipt["held_input_opened"] is False
            and all(receipt[k] is None for k in ("margin", "same_answer", "switch"))
            and set(original_flags) == V1_CHECKS and all(value is True for value in original_flags.values())
            and tuple(receipt["counts"]["fixed_seeds"]) == SEEDS
            and receipt["counts"]["families"] == receipt["counts"]["eligible_families"] == 48,
            "the old safe receipt is not the exact fidelity stop with a sealed outcome body")
    require(all(is_pin(receipt[k]) for k in ORIGIN) and all(
        set(receipt[f"{k}_by_seed"]) == set(map(str, SEEDS)) and all(is_pin(pin) for pin in receipt[f"{k}_by_seed"].values())
        for k in BY_SEED), "original stop lacks exact source and fit commitments")
    per_fit = receipt["fidelity"]["by_seed"]
    require(set(per_fit) == set(map(str, SEEDS)) and all(type(r["receiver_rows"]) is int and r["receiver_rows"] > 0
                                                       for r in per_fit.values())
            and sum(r["receiver_rows"] for r in per_fit.values()) == receipt["fidelity"]["global"]["receiver_rows"],
            "original projected receiver denominators are missing or inconsistent")
    return receipt


def expected_identity(stopped, seed, phase, job):
    return {"study": WORKER_STUDY, "phase": phase, "seed": seed, "array_index": SEEDS.index(seed), "job_id": job,
            "layers": list(LAYERS), "worlds_per_case": WORLDS, "mirrors_per_world": MIRRORS,
            "original_protocol_sha256": ORIGINAL_PROTOCOL_PIN, "calibrated_protocol_sha256": PROTOCOL_PIN,
            "technical_stop_receipt_sha256": TECHNICAL_STOP_PIN, "calibrator_sha256": CALIBRATOR_PIN,
            "original_worker_sha256": ORIGINAL_RUNNER_PIN, "fixed_route_core_sha256": CORE_PIN, "wire_sha256": WIRE_PIN,
            "native_checks": NATIVE_CHECKS, "thresholds": THRESHOLDS, **{k: stopped[k] for k in ORIGIN},
            **{k: stopped[f"{k}_by_seed"][str(seed)] for k in BY_SEED}}


def validate_counts(values):
    require(type(values) is dict and set(values) == set(COUNTS) and all(type(v) is int and v >= 0 for v in values.values()),
            "calibrated census lacks the exact nonnegative integer fields")
    receiver, n, zero, parallel, failed, rotated, dose, result, both, eligible, distinct, cosine, radial, tangent, valid = (
        values[k] for k in COUNTS)
    require(receiver == n + zero and n == parallel + failed + rotated and eligible == n - parallel
            and valid == rotated and valid <= min(distinct, cosine, radial, tangent)
            and max(distinct, cosine, radial, tangent) <= eligible
            and max(0, dose + result - n) <= both <= min(dose, result) <= n and max(dose, result) <= n
            and parallel + rotated <= both <= n - failed,
            "calibrated aggregated counts contradict registered receiver, method, norm, or direction partition")


def metrics_for(counts):
    return {**dict.fromkeys(SUPPORT, counts["receiver_rows"]), **dict.fromkeys(NORMS, counts["nonzero_rows"]),
            **dict.fromkeys(DIRECTIONS, counts["direction_eligible_rows"])}


def verify_measurements(measurements, counts, method):
    needed = {name: n for name, n in metrics_for(counts).items() if n > 0}
    require(type(measurements) is dict and set(measurements) == set(needed),
            "calibrated method measurements lost their exact support, nonzero, or direction denominators")
    for name, row in measurements.items():
        require(type(row) is dict and set(row) == {"count", "mean", "minimum", "maximum"}
                and type(row["count"]) is int and row["count"] == needed[name]
                and all(type(row[key]) in (int, float) and math.isfinite(row[key]) for key in ("mean", "minimum", "maximum")),
                "calibrated scalar summary lost its exact count or finite bounds")
        low, mean, high = (row[k] for k in ("minimum", "mean", "maximum"))
        tolerance = 1e-12 * max(1., high)
        require(0 <= low <= high and low - tolerance <= mean <= high + tolerance,
                "calibrated measurement mean is outside its reported range")
        if name in SUPPORT:
            require(low == int(low) and high == int(high) and high <= 4_096,
                    "represented support bounds must be integral and fit the original projection width")
        if method in ROTATIONS and name in NORMS:
            # The worker checks the unnormalized inequality before reporting
            # its ratio. Allow last-place division error at the boundary.
            require(high <= THRESHOLDS["relative_norm_tolerance"] + 1e-15,
                    "an accepted rotation missed its represented norm window")
        if method in ROTATIONS and name in DIRECTIONS:
            bounds = {DIRECTIONS[0]: (0, THRESHOLDS["maximum_absolute_tangential_cosine"]),
                      DIRECTIONS[1]: (0, THRESHOLDS["maximum_radial_error_over_dose"]),
                      DIRECTIONS[2]: tuple(THRESHOLDS["tangential_norm_ratio"])}
            direction_lo, direction_hi = bounds[name]
            require(direction_lo <= low <= high <= direction_hi, "an accepted rotation exceeded a represented direction bound")
    if counts["receiver_rows"]:
        for statistic in ("mean", "minimum", "maximum"):
            shared = measurements[SUPPORT[2]][statistic]
            require(all(shared <= measurements[name][statistic] + 1e-10 for name in SUPPORT[:2]),
                    "overlap cannot exceed the represented donor or issued support")
        if method == "zero":
            require(all(measurements[key]["maximum"] == 0 for key in SUPPORT), "a zero edit changed represented coordinates")
        if method == "parallel":
            require(all(measurements[SUPPORT[0]] == measurements[name] for name in SUPPORT[1:]),
                    "parallel treatment must retain the exact donor support")
        if method == "failed":
            require(all(measurements[key]["maximum"] == 0 for key in SUPPORT[1:]), "a failed rotation did not retain the base support")


def validate_method(method, group):
    require(type(group) is dict and set(group) == {"counts", "measurements"}, "malformed calibrated method stratum")
    values = group["counts"]
    validate_counts(values)
    rows = values["receiver_rows"]
    if method in ROTATIONS:
        require(values["rotatable_rows"] == rows, "a rotation method contains an unresolved or degenerate row")
    else:
        counter = {"zero": "zero_rows", "parallel": "parallel_rows", "failed": "failed_rows"}[method]
        require(values[counter] == rows, f"calibrated {method} stratum contains a different method's row")
        if method == "failed":
            require(values["dose_matched_rows"] == 0 and values["distinct_from_donor_rows"] == rows,
                    "the exact-base fallback cannot match nonzero donor displacement")
    verify_measurements(group["measurements"], values, method)


def sum_counts(groups):
    groups = list(groups)
    return {name: sum(group[name] for group in groups) for name in COUNTS}


def rates(counts):
    n = counts["nonzero_rows"]
    return {name.removesuffix("_rows") + "_fraction": counts[name] / n if n else None for name in RATE_KEYS}


def validate_receipt(receipt, identity, components, eligible, exact_receiver_rows=None):
    require(type(receipt) is dict and set(receipt) == {*identity, *SUMMARY_FIELDS}
            and all(receipt.get(k) == v and type(receipt[k]) is type(v) for k, v in identity.items())
            and all(value is True for value in receipt["native_checks"].values()),
            "calibrated safe receipt changed the exact native, code, source, fit, phase, or job authority")
    for name, expected in {"stock_components": components, "eligible_components": eligible,
                           "ordered_off_diagonal_cells": eligible * WORLDS * (WORLDS - 1)}.items():
        require(type(receipt[name]) is int and receipt[name] == expected, "calibrated safe receipt lost the required distinct-world cells")
    counts = receipt["counts"]
    validate_counts(counts)
    require(counts["receiver_rows"] > 0
            and (exact_receiver_rows is None or counts["receiver_rows"] == exact_receiver_rows),
            "calibrated receiver denominator differs from the archived original fit")
    given_rates = receipt["rates_over_nonzero_rows"]
    require(given_rates == rates(counts) and all(value is None or type(value) is float for value in given_rates.values()),
            "worker rates disagree with exact nonzero-row counts")
    strata = receipt["method_strata"]
    require(type(strata) is dict and set(strata) == set(METHODS), "calibrated method census is missing a registered method")
    for method, group in strata.items():
        validate_method(method, group)
    require(sum_counts(group["counts"] for group in strata.values()) == counts,
            "calibrated method stratum counts do not reproduce the global fit census")
    return {field: receipt[field] for field in ("counts", "rates_over_nonzero_rows", "method_strata", "eligible_components",
                                               "stock_components", "ordered_off_diagonal_cells", "job_id", "seed")}


def combine_measurements(groups):
    groups = list(groups)
    names = {key for group in groups for key in group}
    combined = {}
    for name in sorted(names):
        rows = [group[name] for group in groups if name in group]
        count = sum(row["count"] for row in rows)
        combined[name] = {"count": count, "mean": math.fsum(row["mean"] * row["count"] for row in rows) / count,
                          "minimum": min(row["minimum"] for row in rows), "maximum": max(row["maximum"] for row in rows)}
    return combined


def support_ratios(measurements):
    if not all(key in measurements for key in SUPPORT):
        return {"sham_to_donor_changed_coordinates": None, "support_intersection_to_union": None}
    donor, sham, shared = (measurements[key]["mean"] * measurements[key]["count"] for key in SUPPORT)
    union = donor + sham - shared
    return {"sham_to_donor_changed_coordinates": sham / donor if donor else None,
            "support_intersection_to_union": shared / union if union else None}


def pool(full):
    total = sum_counts(fit["counts"] for fit in full.values())
    by_method = {}
    for method in METHODS:
        rows = [fit["method_strata"][method] for fit in full.values()]
        counts = sum_counts(row["counts"] for row in rows)
        measurements = combine_measurements(row["measurements"] for row in rows)
        by_method[method] = {"counts": counts, "measurements": measurements, **support_ratios(measurements)}
    all_measurements = combine_measurements(method["measurements"] for method in by_method.values())
    n = total["nonzero_rows"]
    checks = {"nonzero_denominator_positive": n > 0, "both_norms_matched_at_least_99_percent": 100 * total["both_norms_matched_rows"] >= 99 * n > 0,
              "rotatable_at_least_95_percent": 100 * total["rotatable_rows"] >= 95 * n > 0}
    fallback_rows = {name: by_method[name]["counts"]["receiver_rows"] for name in FALLBACKS}
    return {"counts": total, "rates_over_nonzero_rows": rates(total), "measurements": all_measurements,
            "support_ratios_from_changed_coordinate_totals": support_ratios(all_measurements), "method_strata": by_method,
            "fallback_receiver_rows_by_method": fallback_rows, "fidelity_checks": checks, "passed": all(checks.values())}


def reduce(args):
    stopped = original_stop(args.technical_stop_receipt)
    require(len(args.job_ids) == len(SEEDS) and len(set(args.job_ids)) == len(SEEDS) and all(map(is_job, args.job_ids)),
            "provide three independently recorded and distinct full fit job IDs in seed order")
    entries = read_manifest(args.receipt_manifest, args.receipt_manifest_sha256)
    canary = strict_json(read_pinned(args.canary, CANARY_PIN))
    canary_job = canary["job_id"]
    require(is_job(canary_job) and canary_job not in args.job_ids
            and (args.canary_job_id is None or args.canary_job_id == canary_job),
            "calibrated canary must retain its distinct authenticated job ID")
    canary = validate_receipt(canary, expected_identity(stopped, SEEDS[0], "canary", canary_job), 2, 2)
    initial_rows = stopped["fidelity"]["by_seed"]
    full = {}
    for seed, job in zip(SEEDS, args.job_ids):
        key, name = str(seed), receipt_name(seed)
        safe = strict_json(read_pinned(args.stage / name, entries[name]))
        full[key] = validate_receipt(safe, expected_identity(stopped, seed, "full", job),
                                     stopped["counts"]["families"], stopped["counts"]["eligible_families"],
                                     initial_rows[key]["receiver_rows"])
    pooled = pool(full)
    require(pooled["counts"]["receiver_rows"] == stopped["fidelity"]["global"]["receiver_rows"],
            "pooled receiver census differs from the frozen v1 denominator")
    return {"study": STUDY, "scope": "represented BF16 donor-control fidelity only", "fixed_seeds": list(SEEDS),
            "decision": "calibrated_fidelity_pass" if pooled["passed"] else "calibrated_fidelity_miss",
            "calibrated_protocol_sha256": PROTOCOL_PIN, "technical_stop_receipt_sha256": TECHNICAL_STOP_PIN,
            "calibrator_sha256": CALIBRATOR_PIN, "original_worker_sha256": ORIGINAL_RUNNER_PIN, "fixed_route_core_sha256": CORE_PIN,
            "wire_sha256": WIRE_PIN, "canary_sha256": CANARY_PIN, "canary": canary, "pooled": pooled, "by_seed": full,
            "receipt_manifest_sha256": args.receipt_manifest_sha256,
            "safe_receipt_sha256_by_seed": {str(seed): entries[receipt_name(seed)] for seed in SEEDS},
            "job_ids_by_seed": dict(zip(map(str, SEEDS), args.job_ids)),
            "original_receiver_rows_by_seed": {key: initial_rows[key]["receiver_rows"] for key in full},
            "original_nonzero_rows_by_seed": {key: initial_rows[key]["nonzero_rows"] for key in full},
            "checked_native_flags": NATIVE_CHECKS, "thresholds": THRESHOLDS,
            "answer_orientation_opened": False, "treatment_answer_projection_performed": False,
            **{key: stopped[key] for key in (*ORIGIN, *(f"{k}_by_seed" for k in BY_SEED))},
            "grader_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = ArgumentParser(description=__doc__)
    for path in ("stage", "receipt-manifest", "canary", "technical-stop-receipt", "out"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    parser.add_argument("--receipt-manifest-sha256", required=True)
    parser.add_argument("--job-ids", nargs=len(SEEDS), required=True, help="exact independently recorded task IDs in fixed seed order")
    parser.add_argument("--canary-job-id", help="independently recorded canary task ID")
    args = parser.parse_args()
    os.umask(0o077)
    require(not args.out.exists() and not args.out.is_symlink(), "calibrated aggregate needs a fresh output path")
    result = reduce(args)
    with TemporaryDirectory(prefix=".pending-calibrated-fidelity-", dir=args.out.parent) as folder:
        ready = Path(folder) / args.out.name
        ready.write_text(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
        os.link(ready, args.out)


if __name__ == "__main__":
    main()
