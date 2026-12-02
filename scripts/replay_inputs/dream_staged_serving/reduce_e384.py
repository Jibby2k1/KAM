"""Reconstruct all seven paired hardware clocks and frozen numeric gates."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "stage-v1"))
from run_e384 import (BATCH, E361_QUAL, E371_GRADE, MEM_LIMIT, PROJ_LIMIT, QUESTIONS, STUDY, WALL_LIMIT,
                      WINDOW, lane_summary, require)

STAGE = "651c0844223a40017d018e9a534ee7ee50874f57265d1a75d5a7af41c3ab28f9"
POLICY = "79c388591b6bc526713d6d32a516cae144886aa77ee625f8e2e5b0283d68f049"
INTEGER = "1d9c72ce100a7da8b3e18b79383fcc2754799b4e819369cbeeaa76fe2256ca69"
NAMES = ("0-untouched-pretrained", *(f"{seed}-lower_lr_kl05-{arm}"
          for seed in (731201, 731211, 731221) for arm in ("kam", "dot")))
FIDELITY = ("reference_action_mismatches", "baseline_choice_mismatches", "baseline_archived_bit_mismatches",
            "staged_archived_bit_mismatches", "staged_baseline_bit_mismatches")


def sha(raw):
    return sha256(raw).hexdigest()


def valid_time(value, minimum, maximum):
    return type(value) in (int, float) and isfinite(value) and minimum < value <= maximum


def compare(source, qualification):
    archived = qualification.read_bytes()
    require(sha(archived) == E361_QUAL, "bad DREAM archived numeric qualification")
    roots = [source / f"slot-{slot}.safe.json" for slot in range(7)]
    require(set(source.iterdir()) == set(roots), "DREAM hardware comparison has missing or extra runs")
    old = json.loads(archived)["readers"]
    scores = []
    for slot, path in enumerate(roots):
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 64*1024, "invalid terminal file")
        raw = path.read_bytes()
        row = json.loads(raw)
        require(row["study"] == STUDY and row["stage_manifest_sha256"] == STAGE and row["policy_sha256"] == POLICY
                and row["policy_source_sha256"] == INTEGER and row["original_qualification_sha256"] == E361_QUAL
                and row["E371_assessment_sha256"] == E371_GRADE and row["slot"] == slot and row["reader"] == NAMES[slot]
                and row["native_key_opened_or_any_per_row_results_written"] is False and row["questions"] == QUESTIONS
                and row["original_predictions_sha256"] == old[slot]["predictions_sha256"]
                and row["physical_generated_admission_passes"] is True
                and valid_time(row["physical_projected_s"], 0, PROJ_LIMIT)
                and valid_time(row["application_s"], 0, WALL_LIMIT)
                and 0 <= row["generated_source_delta_max"] <= .125
                and 0 < row["peak_memory"]["peak_allocated_bytes"] <= row["peak_memory"]["peak_reserved_bytes"] <= MEM_LIMIT,
                "DREAM hardware terminal custody or guard changed")
        paired = row["clock_windows"]
        registry = range(0, QUESTIONS, WINDOW)
        require(len(paired) == len(registry), "DREAM physical windows incomplete")
        for index, (actual, low) in enumerate(zip(paired, registry, strict=True)):
            require(actual["ordinal_window"] == index and actual["clock_order"] ==
                    (["six", "staged"] if (slot+index)%2 == 0 else ["staged", "six"]),
                    "DREAM matched alternate timing order changed")
            n = min(QUESTIONS,low+WINDOW)-low
            for lane in ("six", "staged"):
                report = actual[lane]
                require(report["window_rows"] == n
                        and all(type(report[k]) is int and report[k] > 0 for k in (
                            "forwards", "physical_slots", "active_layouts"))
                        and BATCH*report["forwards"] == report["physical_slots"] >= report["active_layouts"]
                        and (report["active_layouts"] == 6*n if lane=="six" else 3*n <= report["active_layouts"] <= 6*n)
                        and valid_time(report["ready_window_s"], 0, WALL_LIMIT)
                        and valid_time(report["model_batch_s"], 0, report["ready_window_s"]),
                        "DREAM active versus physical read/timing partition changed")
        replay = {arm: lane_summary([window[arm] for window in paired]) for arm in ("six", "staged")}
        require(replay == row["wall_time_pair"], "DREAM upstream clock summary disagrees with audit")
        counts = row["fidelity_counts"]
        depths = [counts.get(f"layout_count_{step}",0) for step in (3,4,5,6)]
        require(all(type(n) is int and n >= 0 for n in counts.values()) and sum(depths) == QUESTIONS
                and sum(step*count for step,count in zip((3,4,5,6),depths,strict=True))
                    == replay["staged"]["active_layouts"] == counts["staged_logit_triplets_checked"]
                and replay["six"]["active_layouts"] == counts["baseline_logit_triplets_checked"]
                and row["all_prespecified_fidelity_checks_pass"] is all(counts[k]==0 for k in FIDELITY),
                "DREAM archived exact score or active-layout census differs")
        reduced = {"reader_slot": slot, "reader": row["reader"], "terminal_sha256": sha(raw), "windows": paired,
                   "census": counts, "clocks": replay, "all_exact": row["all_prespecified_fidelity_checks_pass"],
                   "peak": row["peak_memory"], "actual_application_s": row["application_s"]}
        six, staged = replay["six"], replay["staged"]
        reduced["paired_savings"] = {metric: 1 - staged[metric]/six[metric] for metric in (
            "all_windows_wall_s", "p95_window_wall_s", "summed_model_batch_s",
            "forwards", "physical_slots", "active_layouts")}
        scores.append(reduced)
    med = {metric: median(entry["paired_savings"][metric] for entry in scores)
           for metric in scores[0]["paired_savings"]}
    all_positive = all(row["paired_savings"]["all_windows_wall_s"] > 0 for row in scores)
    latency = med["all_windows_wall_s"] >= .20 and all_positive and med["p95_window_wall_s"] > 0
    exact = all(row["all_exact"] for row in scores)
    return {"study": STUDY, "stage_manifest_sha256": STAGE, "frozen_policy_sha256": POLICY,
            "original_qualification_sha256": E361_QUAL, "seven_matched_readers": True,
            "counts_measured_on_development_workload_including_fit_and_calibration_rows": True,
            "all_fidelity_checks_exact": exact, "all_ready_wall_pairs_positive": all_positive,
            "passes_registered_timing_effect": latency, "passes_timing_and_fidelity": latency and exact,
            "median_paired_savings": med, "all_cells": scores,
            "native_question_id_layout_scores_answer_keys_or_raw_model_data_exported": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("cells", "qualification", "output"):
        parser.add_argument("--"+field,type=Path,required=True)
    args = parser.parse_args()
    output = compare(args.cells, args.qualification)
    data = (json.dumps(output, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    with args.output.open("xb") as writer:
        writer.write(data)
    print(sha(data))
