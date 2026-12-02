"""Replay seven sealed DREAM model outputs and generated/physical binders without author data."""
from argparse import ArgumentParser
from math import fsum, isclose
import os
from pathlib import Path
import struct

from common_e361 import (ADMISSION, APPLICATION_MAX, CHECKPOINTS, CHECKS, COMPUTE_PIN, MAX_WIRE,
                          PREDICTIONS, PROJECTION_MAX, PROSPECT_SHA, REGISTRY_PIN, ROW, RUN_FILES,
                          SOURCE_PIN, STUDY, TERMINAL, binding, check_stage, coordinates, digest,
                          encode, exact_fields, finite, good_memory, hash_string, inherit,
                          positive, private_dir, read_doc, require, validate_receipt, validate_wire)
from project_e361 import PLANS, Stop, seal


def same_binding(record, fields, expected):
    return (exact_fields(record, fields) and type(record["slot"]) is int and
            all(record[k] == value for k, value in expected.items()))


def admitted(record, expected, occupied):
    require(same_binding(record, ADMISSION, expected) and record["passed"] is True and
            record["native_wire_opened_before_admission"] is False and good_memory(record["memory"]) and
            positive(record["setup_s"]) and positive(record["projected_s"]) and
            record["setup_s"] < record["projected_s"] <= PROJECTION_MAX,
            "DREAM-generated-admission-not-qualified")
    cells = record["cells"]
    require(type(cells) is list and len(cells) == len(occupied), "DREAM-generated-admission-lane-roster-changed")
    durations = []
    for cell, (mode, width, count) in zip(cells, occupied, strict=True):
        require(exact_fields(cell, {"mode", "width", "batches", "generated_checks", "reference_max_delta", "seconds"}) and
                type(cell["width"]) is type(cell["batches"]) is int and
                (cell["mode"], cell["width"], cell["batches"]) == (mode, width, count) and
                exact_fields(cell["generated_checks"], CHECKS) and all(v is True for v in cell["generated_checks"].values()) and
                finite(cell["reference_max_delta"]) and 0 <= cell["reference_max_delta"] <= .125 and
                type(cell["seconds"]) is list and len(cell["seconds"]) == 2 and
                all(positive(t) for t in cell["seconds"]), "DREAM-generated-geometry-or-numeric-coverage-missing")
        durations.append((count + 1) * max(cell["seconds"]))
    require(isclose(record["setup_s"] + 1.30 * fsum(durations) + 60., record["projected_s"],
                    rel_tol=1e-12, abs_tol=1e-10), "DREAM-forecast-not-reproducible")


def typed_float(value, bf16=False):
    if not finite(value) or not -3.3895313893e38 <= value <= 3.3895313893e38:
        return False
    word = struct.pack(">f", value)
    return struct.unpack(">f", word)[0] == value and (not bf16 or word[2:] == b"\0\0")


def authenticate_scores(record, expected, pin, receipt, registry, occupied, wire, phase, n):
    weights = registry[expected["model_key"]]
    require(same_binding(record, PREDICTIONS, expected) and record["status"] == "complete" and
            record["admission_sha256"] == pin and record["source_wire_sha256"] == receipt["blind_wire_sha256"] and
            record["letter_token_ids"] == receipt["letter_token_ids"] and
            record["base_checkpoint_registry_sha256"] == REGISTRY_PIN and
            record["adapter_sha256"] == weights["adapter_sha256"] and
            record["model_fingerprints_sha256"] == digest(weights["model_fingerprints"].encode()) and
            good_memory(record["memory"]) and positive(record["application_s"]) and record["application_s"] <= APPLICATION_MAX,
            "DREAM-checkpoint-or-application-receipt-changed")
    timers = record["width_timing"]
    require(type(timers) is list and len(timers) == len(occupied), "DREAM-native-timer-roster-changed")
    durations = []
    for timer, (mode, width, count) in zip(timers, occupied, strict=True):
        require(exact_fields(timer, {"mode", "width", "seconds", "first_native_batch_repeat_exact"}) and
                type(timer["width"]) is int and (timer["mode"], timer["width"]) == (mode, width) and
                timer["first_native_batch_repeat_exact"] is True and type(timer["seconds"]) is list and
                len(timer["seconds"]) == count and all(positive(t) for t in timer["seconds"]),
                "DREAM-native-batch-clock-or-repeat-parity-changed")
        durations.extend(timer["seconds"])
    wall = fsum(durations)
    require(wall <= record["application_s"], "DREAM-native-batches-exceed-whole-clock")
    rows = record["rows"]
    require(type(rows) is list and len(rows) == len(wire) == 6*n, "DREAM-prediction-retained-denominator-changed")
    for row, token_doc, key in zip(rows, wire, coordinates(phase, n), strict=True):
        require(type(row) is dict and type(row.get("ordinal")) is type(row.get("solution")) is int and
                (row["ordinal"], row["mode"], row["solution"]) == key, "DREAM-native-prediction-coordinate-changed")
        if key[1] in PLANS:
            require(exact_fields(row, ROW | {"target_tokens", "chars", "logprob_sum"}) and
                    type(row["target_tokens"]) is type(row["chars"]) is int and
                    row["target_tokens"] == len(token_doc["tokens"]) - token_doc["prefix"] and
                    row["chars"] == token_doc["chars"] and typed_float(row["logprob_sum"]) and row["logprob_sum"] <= 0,
                    "DREAM-option-likelihood-or-extent-invalid")
        else:
            require(exact_fields(row, ROW | {"logits"}) and type(row["logits"]) is list and
                    len(row["logits"]) == 3 and all(typed_float(v, bf16=True) for v in row["logits"]),
                    "DREAM-three-candidate-BF16-logits-invalid")
    return rows, wall


def qualification(blind, phase, reader_pin, results, registry, tokenizer_files, n=2040):
    require(set(registry) == set(CHECKPOINTS), "DREAM-parent-checkpoint-roster-changed")
    private_dir(blind)
    private_dir(results)
    require({x.name for x in blind.iterdir()} == {"reader-receipt.json", "blind-wire.json"} and
            {x.name for x in results.iterdir()} == {f"run-{slot:02d}" for slot in range(7)},
            "DREAM-exact-seven-run-or-numeric-bundle-roster-required")
    receipt, _ = read_doc(blind / "reader-receipt.json", 65536, reader_pin)
    validate_receipt(receipt, phase, tokenizer_files, n=n)
    occupied = [(r["mode"], r["width"], r["batches"]) for r in receipt["physical_geometry"] if r["batches"]]
    verified = []
    for slot in range(7):
        folder = results / f"run-{slot:02d}"
        private_dir(folder)
        require({path.name for path in folder.iterdir()} == RUN_FILES, "DREAM-run-package-not-exact")
        expected = binding(phase, reader_pin, slot)
        terminal, tpin = read_doc(folder / "terminal.json", 16384)
        require(same_binding(terminal, TERMINAL, expected) and terminal["status"] == "complete" and
                terminal["gold_accessed"] is False and type(terminal["responses"]) is int and
                terminal["responses"] == 6*n and hash_string(terminal["admission_sha256"]) and
                hash_string(terminal["predictions_sha256"]), "DREAM-seven-completed-blind-terminals-required")
        physical, apin = read_doc(folder / "admission.json", 65536, terminal["admission_sha256"])
        admitted(physical, expected, occupied)
        verified.append((folder, expected, terminal, tpin, physical, apin))
    # All terminals and admissions were validated before reading the score roster.
    wire, _ = read_doc(blind / "blind-wire.json", MAX_WIRE, receipt["blind_wire_sha256"])
    validate_wire(wire, receipt, phase, n=n)
    scores, readers = [], []
    for folder, expected, terminal, tpin, physical, apin in verified:
        vals, ppin = read_doc(folder / "predictions.json", 8 << 20, terminal["predictions_sha256"])
        rows, measured = authenticate_scores(vals, expected, apin, receipt, registry, occupied, wire, phase, n)
        scores.append(rows)
        readers.append({
            "slot": expected["slot"], "model_key": expected["model_key"], "terminal_sha256": tpin,
            "admission_sha256": apin, "predictions_sha256": ppin, "adapter_sha256": vals["adapter_sha256"],
            "model_fingerprints_sha256": vals["model_fingerprints_sha256"],
            "projected_s": physical["projected_s"], "application_s": vals["application_s"],
            "measured_batch_s": measured, "memory": vals["memory"],
            "maximum_generated_reference_difference": max(row["reference_max_delta"] for row in physical["cells"]),
        })
    safe = {"study": STUDY, "status": "all-seven-DREAM-readers-sealed-before-author-key",
            "protocol_sha256": PROSPECT_SHA, "computational_protocol_sha256": COMPUTE_PIN,
            "source_receipt_sha256": SOURCE_PIN, "reader_receipt_sha256": reader_pin, "phase": phase,
            "base_checkpoint_registry_sha256": REGISTRY_PIN, "blind_wire_sha256": receipt["blind_wire_sha256"],
            "native_rows": n, "scores_per_checkpoint": 6*n, "physical_geometry": receipt["physical_geometry"],
            "gold_accessed": False, "raw_predictions_exported_in_receipt": False, "readers": readers}
    return safe, scores, wire


def replay(args):
    check_stage()
    _, _, base = inherit(args)
    parent = base.verify_parent(args.e314)
    registry = base.decode((parent / "engine" / "checkpoints.json").read_bytes())["models"]
    return qualification(args.blind, args.phase, args.reader_receipt_sha256, args.results, registry,
                         base.TOKENIZER_FILES)


def replay_seal(args):
    safe, rows, wire = replay(args)
    remote, observed = read_doc(args.qualification, 65536, args.qualification_sha256)
    require(remote == safe and digest(encode(safe)) == observed and safe["gold_accessed"] is False,
            "owner-DREAM-seven-reader-replay-differs-from-sealed-qualification")
    return safe, rows, wire


def arguments(cli):
    for name in ("e350", "e346", "e334", "e314", "blind", "results"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--phase", choices=("ordinary", "letters"), required=True)
    cli.add_argument("--reader-receipt-sha256", required=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    try:
        print(seal(args.output, encode(replay(args)[0])))
    except (Stop, ValueError, OSError, RuntimeError, KeyError, TypeError):
        raise SystemExit("E361 qualification stopped. No author source or gold was opened.") from None
