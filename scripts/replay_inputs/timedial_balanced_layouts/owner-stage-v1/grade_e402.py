"""Authenticate the E402 numeric seal before opening the existing E389 owner key."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import common_e402 as c
from common_e402 import (MODES, PROTOCOL, QUESTIONS, REGISTRY, SLOTS, STUDY, WIDTHS,
                         exact, fields, finite, read as read_json, require, sha, validate_reader)
from metrics_e402 import DRAWS, grade

CAP_BYTES = 16 * 1024**2
PARENT_QUALIFICATION = "9c7a342f61cefbc557d861fc6cd85373e3745a2b456051ac41ac0b450ef88e5f"
RUN_FILES = {"admission.json", "predictions.json", "terminal.json"}
KEY_BINDINGS = c.PARENT_OWNER_FIELDS - {"grade_key_sha256", "nonce_hex", "native_questions"}

CHECKS = {"repeat_exact", "permutation_exact", "causal_future_exact", "visible_effect_positive",
          "valid_padding_positions_exact", "projection_decisions_exact", "finite_target_values"}
BINDING_FIELDS = {"study", "protocol_sha256", "source_sha256", "reader_receipt_sha256",
                  "stage_sha256", "wire_sha256", "slot", "model_key"}
def memory(value):
    return (fields(value, ("peak_allocated_bytes", "peak_reserved_bytes"))
            and all(type(x) is int for x in value.values())
            and 0 < value["peak_allocated_bytes"] <= value["peak_reserved_bytes"] <= 80 * 1024**3)


def binding(receipt, receipt_pin, stage_pin, slot):
    return {"study": STUDY, "protocol_sha256": PROTOCOL, "source_sha256": receipt["source_sha256"],
            "reader_receipt_sha256": receipt_pin, "stage_sha256": stage_pin, "wire_sha256": receipt["wire_sha256"],
            "slot": slot, "model_key": SLOTS[slot]}


def check_seal_head(seal, receipt, receipt_pin, stage_pin, *, n):
    expected = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage_pin,
                "reader_receipt_sha256": receipt_pin, "registry_sha256": REGISTRY, "wire_sha256": receipt["wire_sha256"],
                "questions": n, "seven_frozen_readers_complete": True,
                "all_terminals_admitted_before_numeric_results": True,
                "author_labels_accessed_or_exported": False, "per_item_results_exported": False,
                "parent_reader_receipt_sha256": receipt["parent_reader_receipt_sha256"],
                "parent_prediction_seal_sha256": PARENT_QUALIFICATION,
                "original_full_02_rows_per_model": 2*n,
                "original_full_02_logits_bitwise_all_models": True}
    require(fields(seal, expected.keys() | {"readers"}) and exact(seal, expected) and
            type(seal["readers"]) is list and len(seal["readers"]) == len(SLOTS), "prediction_only_seal_scope_changed")


def admit_terminal(path, record, expected, *, n):
    metrics = {"status": "complete", "rows": n * len(MODES), "native_key_accessed": False}
    require(fields(record, {"slot", "model_key", "terminal_sha256", "predictions_sha256", "admission_sha256",
                           "adapter_sha256", "frozen_model_sha256", "maximum_generated_reference_difference",
                           "generated_budget_s", "application_s", "memory", "scoring_s_per_mode"})
            and exact(record, {"slot": expected["slot"], "model_key": expected["model_key"]})
            and all(sha(record[key]) for key in ("terminal_sha256", "predictions_sha256", "admission_sha256")),
            "pre_key_reader_summary_changed")
    terminal = read_json(path, record["terminal_sha256"], limit=16_384)
    pins = {key: record[key] for key in ("predictions_sha256", "admission_sha256")}
    values = expected | metrics | pins
    require(fields(terminal, values) and exact(terminal, values), "scoring_terminal_binding_changed")


def admission(path, record, expected, geometry):
    result = read_json(path, record["admission_sha256"], limit=32_768)
    extras = {"qualification", "setup_s", "projected_s", "memory", "native_wire_opened_before_admission"}
    require(fields(result, BINDING_FIELDS | extras)
            and exact(result, expected | {"native_wire_opened_before_admission": False})
            and memory(result["memory"]) and finite(result["setup_s"]) and finite(result["projected_s"])
            and 0 < result["setup_s"] < result["projected_s"] <= 900
            and type(result["qualification"]) is list and len(result["qualification"]) == len(geometry),
            "generated_admission_changed")
    for lane, scope in zip(result["qualification"], geometry, strict=True):
        require(fields(lane, scope.keys() | {"checks", "reference_max_abs_error", "timed_seconds"})
                and exact(lane, scope) and fields(lane["checks"], CHECKS)
                and all(flag is True for flag in lane["checks"].values())
                and finite(lane["reference_max_abs_error"]) and 0 <= lane["reference_max_abs_error"] <= .125
                and type(lane["timed_seconds"]) is list and len(lane["timed_seconds"]) == 2
                and all(finite(x) and x > 0 for x in lane["timed_seconds"]), "generated_lane_admission_changed")
    projected = result["setup_s"] + 1.30 * sum(
        (lane["batches"] + 1) * max(lane["timed_seconds"]) for lane in result["qualification"]
    ) + 60
    require(projected == result["projected_s"] and exact(record, {
        "maximum_generated_reference_difference": max(lane["reference_max_abs_error"] for lane in result["qualification"]),
        "generated_budget_s": result["projected_s"],
    }), "generated_projection_arithmetic_changed")


def read_predictions(path, record, expected, geometry, *, n):
    result = read_json(path, record["predictions_sha256"], limit=CAP_BYTES)
    extras = {"logits", "timing", "admission_sha256", "adapter_sha256", "frozen_model_sha256",
              "registry_sha256", "memory", "application_s"}
    require(fields(result, BINDING_FIELDS | extras)
            and exact(result, expected | {"admission_sha256": record["admission_sha256"], "registry_sha256": REGISTRY})
            and exact(result, {key: record[key] for key in ("adapter_sha256", "frozen_model_sha256", "memory", "application_s")})
            and memory(result["memory"]) and finite(result["application_s"]) and 0 < result["application_s"] <= 1120
            and sha(result["frozen_model_sha256"])
            and (result["adapter_sha256"] is None if expected["slot"] == 0 else sha(result["adapter_sha256"])),
            "frozen_prediction_binding_or_resources_changed")
    timing = result["timing"]
    require(type(timing) is list and len(timing) == len(geometry), "observed_timing_roster_changed")
    by_mode = dict.fromkeys(MODES, 0.0)
    for row, lane in zip(timing, geometry, strict=True):
        common = {k: lane[k] for k in ("mode", "width", "batches")}
        require(fields(row, common.keys() | {"summed_seconds", "first_batch_exact"})
                and exact(row, common | {"first_batch_exact": True})
                and finite(row["summed_seconds"]) and row["summed_seconds"] > 0, "observed_timing_or_first_repeat_changed")
        by_mode[row["mode"]] += row["summed_seconds"]
    require(record["scoring_s_per_mode"] == by_mode, "sealed_timing_sum_changed")
    return prediction_coordinates(result["logits"], geometry, n=n)


def prediction_coordinates(rows, geometry, *, n):
    require(type(rows) is list and len(rows) == n * len(MODES), "prediction_denominator_changed")
    positions, numeric = [], [[] for _ in range(n)]
    observed = Counter()
    for row, (ordinal, mode) in zip(rows, product(range(n), MODES), strict=True):
        require(fields(row, ("ordinal", "mode", "bucket", "logits"))
                and exact(row, {"ordinal": ordinal, "mode": mode})
                and type(row["bucket"]) is int and row["bucket"] in WIDTHS
                and type(row["logits"]) is list and len(row["logits"]) == 4
                and all(finite(value) and abs(value) <= 3.4028234663852886e38 for value in row["logits"]),
                "invalid_or_repeated_prediction_coordinate")
        observed[mode, row["bucket"]] += 1
        positions.append(row["bucket"])
        numeric[ordinal].append(row["logits"])
    require(observed == {(lane["mode"], lane["width"]): lane["rows"] for lane in geometry}, "prediction_lane_census_changed")
    return numeric, positions


def reopen_scores(args, *, n):
    require(sha(args.stage_sha256), "invalid_held_stage_pin")
    receipt = validate_reader(read_json(args.reader_receipt, args.receipt_sha256, limit=20_000), n)
    seal = read_json(args.seal, args.seal_sha256, private=False)
    check_seal_head(seal, receipt, args.receipt_sha256, args.stage_sha256, n=n)
    require(args.results.is_dir() and not args.results.is_symlink() and
            {p.name for p in args.results.iterdir()} == {f"run-{i:02d}" for i in range(len(SLOTS))},
            "seven_result_directories_required")
    jobs = []
    for slot, record in enumerate(seal["readers"]):
        folder = args.results / f"run-{slot:02d}"
        require(folder.is_dir() and not folder.is_symlink() and {p.name for p in folder.iterdir()} == RUN_FILES,
                "result_directory_scope_changed")
        expected = binding(receipt, args.receipt_sha256, args.stage_sha256, slot)
        admit_terminal(folder / "terminal.json", record, expected, n=n)
        jobs.append((folder, record, expected))

    scores, initial_geometry = [], None
    for folder, record, expected in jobs:
        admission(folder / "admission.json", record, expected, receipt["geometry"])
        numeric, geometry = read_predictions(folder / "predictions.json", record, expected, receipt["geometry"], n=n)
        if initial_geometry is None:
            initial_geometry = geometry
        require(geometry == initial_geometry, "reader_score_ordinal_geometry_differs_across_checkpoints")
        scores.append(numeric)
    require(len({row["frozen_model_sha256"] for row in seal["readers"]}) == 1
            and len({row["adapter_sha256"] for row in seal["readers"][1:]}) == 6, "checkpoint_pairing_changed")
    return scores, receipt, seal


def key_rows_for_grade(key, bound, *, n):
    require(fields(key, KEY_BINDINGS | {"rows"}) and exact(key, bound)
            and type(key["rows"]) is list and len(key["rows"]) == n, "owner_key_binding_or_denominator_changed")
    group_of_original = {}
    for ordinal, row in enumerate(key["rows"]):
        require(fields(row, ("ordinal", "component", "original_component", "gold", "negative_rules", "duplicate_literals"))
                and exact(row, {"ordinal": ordinal}) and sha(row["component"]) and sha(row["original_component"])
                and type(row["duplicate_literals"]) is bool, "invalid_owner_key_coordinate")
        scalar = row["gold"]
        require(type(scalar) is list and len(scalar) == 2 and all(type(i) is int and 0 <= i <= 3 for i in scalar)
                and scalar[0] < scalar[1], "invalid_canonical_TwoBest_gold")
        rules = row["negative_rules"]
        require(type(rules) is list and len(rules) == 4 and
                all(r is None if i in scalar else type(r) is int and r in (0, 1, 2, 3)
                    for i, r in enumerate(rules)), "invalid_aligned_negative_rules")
        require(group_of_original.setdefault(row["original_component"], row["component"]) == row["component"],
                "original_dialogue_component_not_contained_in_source_proxy")
    return key["rows"]


def owner_grade(args, *, n=QUESTIONS, draws=DRAWS):
    # Every sealed terminal, admission and numeric output is reauthenticated before the prior owner key can open.
    scores, receipt, seal = reopen_scores(args, n=n)
    if n == QUESTIONS:
        require(exact(receipt, NATIVE_ANCESTRY), "frozen_native_E389_ancestry_changed")
    new = read_json(args.custody, args.custody_sha256)
    expected = {
        "study": STUDY, "protocol_sha256": PROTOCOL, "native_questions": n,
        "new_reader_receipt_sha256": args.receipt_sha256, "new_reader_wire_sha256": receipt["wire_sha256"],
        **{name: receipt[name] for name in ("parent_source_stage_sha256", "parent_source_receipt_sha256",
            "parent_reader_receipt_sha256", "parent_reader_wire_sha256")},
    }
    require(fields(new, c.OWNER_FIELDS) and exact(new, expected) and sha(new["parent_custody_sha256"])
            and sha(new["parent_grade_key_sha256"]), "E402_owner_custody_binding_changed")
    old = read_json(args.e389_projection/"owner-private"/"custody.private.json", new["parent_custody_sha256"])
    bound = {"study": c.PARENT_STUDY, "protocol_sha256": c.PARENT_PROTOCOL, "source_lock_sha256": c.SOURCE_LOCK,
             "source_receipt_sha256": receipt["parent_source_receipt_sha256"],
             "reader_receipt_sha256": receipt["parent_reader_receipt_sha256"],
             "blind_wire_sha256": receipt["parent_reader_wire_sha256"]}
    require(fields(old, c.PARENT_OWNER_FIELDS) and exact(old, bound | {
        "native_questions": n, "grade_key_sha256": new["parent_grade_key_sha256"],
    }) and sha(old["nonce_hex"]), "E389_owner_custody_binding_changed")
    key = read_json(args.e389_projection/"owner-private"/"grade-key.private.json",
                    old["grade_key_sha256"], limit=CAP_BYTES)
    records = key_rows_for_grade(key, bound, n=n)
    return {"study": STUDY, "protocol_sha256": PROTOCOL, "e402_reader_stage_sha256": args.stage_sha256,
            "e402_reader_receipt_sha256": args.receipt_sha256, "e402_prediction_seal_sha256": args.seal_sha256,
            "e389_source_receipt_sha256": receipt["parent_source_receipt_sha256"],
            "e389_reader_receipt_sha256": receipt["parent_reader_receipt_sha256"],
            "e389_prediction_seal_sha256": seal["parent_prediction_seal_sha256"],
            "original_full_02_exact_rows_per_model": seal["original_full_02_rows_per_model"],
            "prediction_books_authenticated_before_owner_key": True, "same_E389_panel": True,
            "canonical_tie": "lower original randomized canonical option index",
            "metric_results": grade(scores, records, n=n, draws=draws)}


NATIVE_ANCESTRY = {
    "source_sha256": "771126fcbb7441fce4a6f3a1fce4a1b3c0ebaaa24ed5b443a7fa1d9723745481",
    "parent_source_receipt_sha256": "ffd348d78568f9392f29b6f0f382e0728c214de0e9c6ad318ddbc7280c534c20",
    "parent_reader_receipt_sha256": "3f70d16185c2f4e1f549256b2cf53eddcf9d0168b6fb2f0d00bd2802c40e4103",
    "parent_reader_wire_sha256": "031d0c4b244875136cd5e6dfe57269715ba7aee5afd0ee39211acb5270f820e9",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "reader-receipt", "seal", "custody", "e389-projection", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("stage-sha256", "receipt-sha256", "seal-sha256", "custody-sha256"):
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args()
    c.verify_protocol()
    print(c.write(args.output, c.encode(owner_grade(args))))


if __name__ == "__main__":
    main()
