"""Validate the unchanged TabFact accuracy output and revised timing admission."""
from argparse import ArgumentParser
import json
from pathlib import Path

from timing_profile import check_profile
from verify_terminal import STAGE, fixed_pairs, read, scheduler, sha, validate_score


JOB = "53724679"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--sacct", required=True, type=Path)
    parser.add_argument("--aggregate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan_path = STAGE / "protocol.json"
    plan = read(plan_path)
    scheduler_report = scheduler(args.sacct, JOB)
    assert scheduler_report["state"] == "COMPLETED" and scheduler_report["exit_code"] == "0:0"
    timing_path = args.run / "timing-admission.json"
    timing = read(timing_path)
    check_profile(timing, plan)
    assert timing["go"]
    terminal_path = args.run / "terminal.json"
    terminal = read(terminal_path)
    assert set(terminal) == {"status", "completed_models", "benchmark_prompts_deserialized", "outputs", "elapsed_s",
                            "protocol_sha256", "admission_sha256"}
    assert (terminal["status"], terminal["completed_models"], terminal["benchmark_prompts_deserialized"]) == (
        "complete", 7, True
    )
    assert terminal["protocol_sha256"] == sha(plan_path) and terminal["admission_sha256"] == sha(timing_path)
    assert set(terminal["outputs"]) == fixed_pairs(plan)
    assert all(len(value) == 64 and int(value, 16) >= 0 for value in terminal["outputs"].values())
    scores = read(args.aggregate)
    validate_score(scores, plan, terminal_path)
    outcome = {"experiment": "E149", "scheduler": scheduler_report, "terminal": terminal,
               "terminal_sha256": sha(terminal_path), "timing": timing, "official_scores": scores,
               "official_scores_sha256": sha(args.aggregate)}
    with args.output.open("x") as stream:
        json.dump(outcome, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
