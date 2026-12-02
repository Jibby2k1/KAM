"""Verify immutable TimeDial scoring custody without author labels or text."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from itertools import product
import re

from common_e389 import MODES, QUESTIONS, STUDY, WIDTHS, doc, require, stage_key, write
from read_e389 import REGISTRY_PIN, SLOTS, binding, validated_receipt


CHECKS = {"repeat_exact", "permutation_exact", "causal_future_exact", "visible_effect_positive",
          "valid_padding_positions_exact", "projection_decisions_exact", "finite_target_values"}
HEX = re.compile(r"[a-f0-9]{64}\Z")
MAX_MEMORY = 80 * 1024**3
FILES = {"admission.json", "predictions.json", "terminal.json"}


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def memory(value):
    return (type(value) is dict and set(value) == {"peak_allocated_bytes", "peak_reserved_bytes"}
            and all(type(x) is int for x in value.values())
            and 0 < value["peak_allocated_bytes"] <= value["peak_reserved_bytes"] <= MAX_MEMORY)


def exact_values(record, expected):
    return type(record) is dict and all(key in record and record[key] == value for key, value in expected.items())


def sha(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def seal(args, *, include_predictions=False):
    receipt = validated_receipt(args)
    run_dirs = [args.results / f"run-{slot:02d}" for slot in range(len(SLOTS))]
    require({folder.name for folder in args.results.iterdir()} == {folder.name for folder in run_dirs},
            "TimeDial scoring directory roster changed")
    sealed = []
    for slot, folder in enumerate(run_dirs):
        require(folder.is_dir() and not folder.is_symlink() and {p.name for p in folder.iterdir()} == FILES,
                "TimeDial reader path or file roster changed")
        expected = binding(args, receipt, slot)
        terminal, pin = doc(folder / "terminal.json", 16_384)
        require(exact_values(terminal, expected | {"status": "complete", "rows": len(MODES)*QUESTIONS,
                                                   "native_key_accessed": False})
                and set(terminal) == set(expected) | {"status", "rows", "native_key_accessed",
                                                      "admission_sha256", "predictions_sha256"}
                and sha(terminal["admission_sha256"]) and sha(terminal["predictions_sha256"]),
                "TimeDial terminal fields or binding changed")
        sealed.append((folder, expected, terminal, pin))

    summary, ordered_logits = [], []
    for folder, expected, terminal, pin in sealed:
        admission_pin = terminal["admission_sha256"]
        prediction_pin = terminal["predictions_sha256"]
        admit, _ = doc(folder / "admission.json", 32_768, admission_pin)
        require(exact_values(admit, expected | {"native_wire_opened_before_admission": False})
                and set(admit) == set(expected) | {"native_wire_opened_before_admission", "memory",
                                                     "setup_s", "projected_s", "qualification"}
                and memory(admit["memory"]) and finite(admit["setup_s"]) and finite(admit["projected_s"])
                and 0 < admit["setup_s"] < admit["projected_s"] <= 900
                and len(admit["qualification"]) == len(receipt["geometry"]), "TimeDial generated receipt differs")
        for row, geometry in zip(admit["qualification"], receipt["geometry"], strict=True):
            tests, delta, durations = (row[k] for k in ("checks", "reference_max_abs_error", "timed_seconds"))
            require(exact_values(row, geometry)
                    and set(row) == set(geometry) | {"checks", "reference_max_abs_error", "timed_seconds"}
                    and set(tests) == CHECKS and all(flag is True for flag in tests.values())
                    and finite(delta) and 0 <= delta <= .125 and len(durations) == 2
                    and all(finite(t) and t > 0 for t in durations), "TimeDial generated geometry failed")
        prediction, _ = doc(folder / "predictions.json", 16 * 1024**2, prediction_pin)
        require(exact_values(prediction, expected | {"admission_sha256": admission_pin, "registry_sha256": REGISTRY_PIN})
                and set(prediction) == set(expected) | {"admission_sha256", "registry_sha256", "memory",
                                                          "application_s", "frozen_model_sha256",
                                                          "adapter_sha256", "logits", "timing"}
                and memory(prediction["memory"]) and finite(prediction["application_s"])
                and 0 < prediction["application_s"] <= 1120 and sha(prediction["frozen_model_sha256"])
                and (prediction["adapter_sha256"] is None if expected["slot"] == 0
                     else sha(prediction["adapter_sha256"])), "TimeDial actual runtime or checkpoint seal differs")
        logits = prediction["logits"]
        coordinates = list(product(range(QUESTIONS), MODES))
        require(type(logits) is list and len(logits) == len(coordinates), "incomplete TimeDial scores")
        occupancy = {}
        for row, (ordinal, mode) in zip(logits, coordinates, strict=True):
            require(type(row) is dict and set(row) == {"ordinal", "mode", "bucket", "logits"}
                    and type(row["ordinal"]) is int and row["ordinal"] == ordinal and row["mode"] == mode
                    and type(row["bucket"]) is int and row["bucket"] in WIDTHS
                    and type(row["logits"]) is list and len(row["logits"]) == 4
                    and all(finite(value) for value in row["logits"]), "TimeDial score row shape differs")
            bucket = mode, row["bucket"]
            occupancy[bucket] = occupancy.get(bucket, 0) + 1
        require(occupancy == {(lane["mode"], lane["width"]): lane["rows"] for lane in receipt["geometry"]},
                "TimeDial score geometry differs")
        timing = prediction["timing"]
        require(len(timing) == len(receipt["geometry"]), "TimeDial measured geometry incomplete")
        clock = {mode: 0.0 for mode in MODES}
        for row, geometry in zip(timing, receipt["geometry"], strict=True):
            require(exact_values(row, {field: geometry[field] for field in ("mode", "width", "batches")})
                    and set(row) == {"mode", "width", "batches", "first_batch_exact", "summed_seconds"}
                    and row["first_batch_exact"] is True and finite(row["summed_seconds"])
                    and row["summed_seconds"] > 0, "TimeDial timing or first-batch audit differs")
            clock[row["mode"]] += row["summed_seconds"]
        if include_predictions:
            ordered_logits.append(logits)
        summary.append({"slot": expected["slot"], "model_key": expected["model_key"],
                        "terminal_sha256": pin, "predictions_sha256": prediction_pin,
                        "admission_sha256": admission_pin, "adapter_sha256": prediction["adapter_sha256"],
                        "frozen_model_sha256": prediction["frozen_model_sha256"],
                        "maximum_generated_reference_difference": max(
                            lane["reference_max_abs_error"] for lane in admit["qualification"]),
                        "generated_budget_s": admit["projected_s"], "application_s": prediction["application_s"],
                        "memory": prediction["memory"], "scoring_s_per_mode": clock})

    require(len({row["frozen_model_sha256"] for row in summary}) == 1
            and len({row["adapter_sha256"] for row in summary[1:]}) == 6,
            "TimeDial checkpoint comparison is not matched and distinct")
    safe = {"study": STUDY, "protocol_sha256": stage_key(), "stage_sha256": args.stage_sha256,
            "reader_receipt_sha256": args.receipt_sha256, "registry_sha256": REGISTRY_PIN,
            "wire_sha256": receipt["wire_sha256"], "questions": QUESTIONS,
            "seven_frozen_readers_complete": True, "all_terminals_admitted_before_numeric_results": True,
            "author_labels_accessed_or_exported": False, "per_item_results_exported": False,
            "readers": summary}
    return safe, ordered_logits


def cli():
    parser = ArgumentParser(description=__doc__)
    for name in ("blind", "results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "receipt-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    report, _ = seal(args)
    print(write(args.output, report))


if __name__ == "__main__":
    cli()
