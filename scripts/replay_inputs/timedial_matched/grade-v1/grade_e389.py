"""Authenticate the sealed TimeDial readers, then grade with the owner-only key."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat

from metrics_e389 import MODES, QUESTIONS, SLOTS, STUDY, WIDTHS, aggregate, require

PROTOCOL = "42fba28280b9abbf1291646ee408eea0d0973b2a93d8f8e2142c2a1fbaee216f"
SOURCE_LOCK = "d76dd714287f13812f97dbf9b944cb7131d12765b943b40985c308569eb0c47b"
GIT_BLOB = "2684bce1aa5e53da1cc1879079e2b5c946ac7d04"
REGISTRY = "379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
TOKENIZER_FILES = {
    "config.json": "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441",
    "special_tokens_map.json": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc",
    "tokenizer.json": "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    "tokenizer_config.json": "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
}
ANSWER_IDS = [362, 426, 356, 423]
CAP_BYTES = 16 * 1024**2
CHECKS = {"repeat_exact", "permutation_exact", "causal_future_exact", "visible_effect_positive",
          "valid_padding_positions_exact", "projection_decisions_exact", "finite_target_values"}
BINDING_FIELDS = {"study", "protocol_sha256", "source_sha256", "reader_receipt_sha256",
                  "stage_sha256", "wire_sha256", "slot", "model_key"}
KEY_BINDINGS = {"study", "protocol_sha256", "source_lock_sha256", "source_receipt_sha256",
                "blind_wire_sha256", "reader_receipt_sha256"}
CUSTODY_FIELDS = KEY_BINDINGS | {"grade_key_sha256", "nonce_hex", "native_questions"}
HEX = re.compile(r"[0-9a-f]{64}\Z")
RUN_FILES = {"admission.json", "predictions.json", "terminal.json"}


def digest(data):
    return sha256(data).hexdigest()


def sha(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def encode(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode()


def unique_object(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "duplicate_owner_JSON_field")
    return value


def invalid_constant(_):
    raise ValueError("nonfinite_owner_JSON_constant")


def read_json(path, limit, pin, *, private=True):
    require(sha(pin), "invalid_expected_SHA256")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        attrs = os.fstat(stream.fileno())
        require(stat.S_ISREG(attrs.st_mode) and 0 < attrs.st_size <= limit, "invalid_owner_input_file")
        if private:
            require(attrs.st_uid == os.getuid() and not attrs.st_mode & 0o077, "unsafe_owner_file_mode")
        data = stream.read(attrs.st_size + 1)
    require(len(data) == attrs.st_size and digest(data) == pin, "owner_input_SHA256_or_byte_count_changed")
    value = json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid_constant)
    require(encode(value) == data, "noncanonical_owner_input_JSON")
    return value


def write_new(path, value):
    data = encode(value)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(data)


def fields(value, expected):
    return type(value) is dict and value.keys() == set(expected)


def exact(value, expected):
    return type(value) is dict and all(key in value and value[key] == item and type(value[key]) is type(item)
                                      for key, item in expected.items())


def finite(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def memory(value):
    return (fields(value, ("peak_allocated_bytes", "peak_reserved_bytes"))
            and all(type(x) is int for x in value.values())
            and 0 < value["peak_allocated_bytes"] <= value["peak_reserved_bytes"] <= 80 * 1024**3)


def reader_receipt(path, pin, *, n):
    receipt = read_json(path, 20_000, pin)
    known = {"study": STUDY, "protocol_sha256": PROTOCOL, "source_lock_sha256": SOURCE_LOCK,
             "source_git_blob_sha1": GIT_BLOB, "tokenizer_files": TOKENIZER_FILES,
             "answer_token_ids": ANSWER_IDS, "rows": n * len(MODES), "answer_key_transferred": False}
    require(fields(receipt, known.keys() | {"source_sha256", "wire_sha256", "geometry"})
            and exact(receipt, known) and sha(receipt["source_sha256"]) and sha(receipt["wire_sha256"]),
            "reader_source_receipt_changed")
    geometry = receipt["geometry"]
    coordinates = list(product(MODES, WIDTHS))
    require(type(geometry) is list and 0 < len(geometry) <= len(coordinates), "invalid_reader_geometry")
    diagram = Counter()
    indices = []
    for lane in geometry:
        require(fields(lane, ("mode", "width", "rows", "batches")), "invalid_reader_geometry")
        mode, width, rows, batches = (lane[key] for key in ("mode", "width", "rows", "batches"))
        require(type(mode) is str and type(width) is type(rows) is type(batches) is int
                and (mode, width) in coordinates and 0 < rows <= n and batches == (rows + 7) // 8,
                "invalid_reader_geometry")
        indices.append(coordinates.index((mode, width)))
        diagram[mode] += rows
    require(indices == sorted(set(indices)) and diagram == dict.fromkeys(MODES, n),
            "nonunique_geometry_or_reader_denominator_changed")
    return receipt


def binding(receipt, receipt_pin, stage_pin, slot):
    return {"study": STUDY, "protocol_sha256": PROTOCOL, "source_sha256": receipt["source_sha256"],
            "reader_receipt_sha256": receipt_pin, "stage_sha256": stage_pin, "wire_sha256": receipt["wire_sha256"],
            "slot": slot, "model_key": SLOTS[slot]}


def check_seal_head(seal, receipt, receipt_pin, stage_pin, *, n):
    expected = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage_pin,
                "reader_receipt_sha256": receipt_pin, "registry_sha256": REGISTRY, "wire_sha256": receipt["wire_sha256"],
                "questions": n, "seven_frozen_readers_complete": True,
                "all_terminals_admitted_before_numeric_results": True,
                "author_labels_accessed_or_exported": False, "per_item_results_exported": False}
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
    terminal = read_json(path, 16_384, record["terminal_sha256"])
    pins = {key: record[key] for key in ("predictions_sha256", "admission_sha256")}
    values = expected | metrics | pins
    require(fields(terminal, values) and exact(terminal, values), "scoring_terminal_binding_changed")


def admission(path, record, expected, geometry):
    result = read_json(path, 32_768, record["admission_sha256"])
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
    result = read_json(path, CAP_BYTES, record["predictions_sha256"])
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
    receipt = reader_receipt(args.reader_receipt, args.receipt_sha256, n=n)
    seal = read_json(args.seal, 65_536, args.seal_sha256, private=False)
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
    return scores, receipt


def validate_source(source, receipt, *, n):
    expected = {"study": STUDY, "protocol_sha256": PROTOCOL, "source_lock_sha256": SOURCE_LOCK,
                "source_sha256": receipt["source_sha256"], "source_git_blob_sha1": GIT_BLOB,
                "source_bytes": 1_613_806, "source_records": n + 342, "native_questions": n,
                "excluded_single_positive_extras": 342, "source_role": "official-test-challenge",
                "native_rows_exported": False}
    require(fields(source, expected.keys() | {"source_top_level"}) and exact(source, expected)
            and source["source_top_level"] in ("array", "integer-id-object"), "owner_source_receipt_changed")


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


def owner_grade(args, *, n=QUESTIONS, draws=20_000):
    # This call authenticates the released reader seal and all covered numeric files before any owner-role file is opened.
    scores, receipt = reopen_scores(args, n=n)
    source = read_json(args.source, 65_536, args.source_receipt_sha256, private=False)
    validate_source(source, receipt, n=n)
    bound = {"study": STUDY, "protocol_sha256": PROTOCOL, "source_lock_sha256": SOURCE_LOCK,
             "source_receipt_sha256": args.source_receipt_sha256, "blind_wire_sha256": receipt["wire_sha256"],
             "reader_receipt_sha256": args.receipt_sha256}
    custody = read_json(args.custody, 65_536, args.custody_sha256)
    require(fields(custody, CUSTODY_FIELDS) and exact(custody, bound | {"native_questions": n})
            and sha(custody["grade_key_sha256"]) and sha(custody["nonce_hex"]), "owner_custody_binding_changed")
    key = read_json(args.grade_key, CAP_BYTES, custody["grade_key_sha256"])
    records = key_rows_for_grade(key, bound, n=n)
    return {
        "study": STUDY, "protocol_sha256": PROTOCOL, "reader_stage_sha256": args.stage_sha256,
        "source_lock_sha256": SOURCE_LOCK, "source_receipt_sha256": args.source_receipt_sha256,
        "prediction_only_seal_sha256": args.seal_sha256, "seven_sealed_readers_authenticated_before_key": True,
        "author_role": "official-test-challenge", "canonical_mirror_indices": [2, 3, 0, 1],
        "tie_convention": "lower randomized canonical option index wins exact ties",
        "scope": "official challenge protocol with frozen readers and locally rendered letter logits",
        "metric_results": aggregate(scores, records, n=n, draws=draws),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "reader-receipt", "seal", "source", "custody", "grade-key", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "receipt-sha256", "seal-sha256", "custody-sha256", "source-receipt-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    print(write_new(args.output, owner_grade(args)))


if __name__ == "__main__":
    main()
