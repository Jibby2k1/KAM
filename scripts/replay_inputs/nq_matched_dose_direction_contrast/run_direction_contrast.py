"""Reproduce the bound NQ grade and append only the paired directional contrasts."""

import os
from pathlib import Path
from unittest.mock import patch

import reduce_direction_contrast as paired
import run_matched_dose_development as previous


PROSPECT = "d868e7ad8cc76e8e88832d2268b09c30341ea0d339366b64b495d208b96963c9"
PREDECESSOR_JOB = "54207033"
REPLAY_STAGE_SHA256 = "c47612bf934a27ce429ab213e92e2116f667ecb9d000f58a85a6a76db38d4f57"


def paired_grade(original_grade, args, context, material, physical):
    native, require = previous.native, previous.require
    stage = Path(os.environ["KAM_PAIRED_NQ_STAGE"])
    output_root = Path(os.environ["KAM_PAIRED_NQ_OUTPUT"])
    stage_pin = os.environ["KAM_PAIRED_NQ_STAGE_SHA256"]
    native.owner_dir(stage)
    native.owner_dir(output_root)
    native.signed(stage / "SOURCE.sha256", stage_pin, bytes_out=False)
    native.signed(stage / "PROSPECT.md", PROSPECT, bytes_out=False)
    require(args.dose_stage_sha256 == REPLAY_STAGE_SHA256 and args.job_id != PREDECESSOR_JOB,
            "expected the frozen predecessor stage and a separate CPU job")
    path = args.output_root / f"behavior-development-{PREDECESSOR_JOB}.safe.json"
    predecessor = native.signed(path, paired.PREDECESSOR_AGGREGATE_SHA256, private=True)
    original_analyze = previous.reduce_behavior.analyze
    original_write = native.write_once
    new_path = output_root / f"direction-contrast-{args.job_id}.safe.json"
    capture = []

    def record_inputs(records, roster):
        require(not capture, "predecessor must issue exactly one analysis")
        capture.append((records, roster))
        return original_analyze(records, roster)

    def verify_then_summarize(expected_path, result):
        require(expected_path == args.output_root / f"behavior-development-{args.job_id}.safe.json"
                and native.canon({**result, "grade_job_id": PREDECESSOR_JOB}) == predecessor
                and len(capture) == 1, "predecessor bytes differ before the separate contrast")
        records, roster = capture[0]
        analysis = paired.analyze(records, roster, predecessor_aggregate_sha256=paired.PREDECESSOR_AGGREGATE_SHA256)
        original_write(new_path, {
            "study": paired.STUDY,
            "prospect_sha256": PROSPECT,
            "stage_sha256": stage_pin,
            "prior_grade_job_id": PREDECESSOR_JOB,
            "prior_grade_sha256": paired.PREDECESSOR_AGGREGATE_SHA256,
            "prior_grade_replayed_byte_exact": True,
            "grade_job_id": args.job_id,
            "seed_jobs": result["seed_jobs"],
            "edited_model_forwards": 0,
            "individual_scores_exported": False,
            "held_role_opened": False,
            "analysis": analysis,
        })

    with patch.object(previous.reduce_behavior, "analyze", record_inputs), patch.object(native, "write_once", verify_then_summarize):
        original_grade(args, context, material, physical)
    require(new_path.is_file(), "the separate safe contrast is missing")
    return new_path


def main():
    original_grade = previous.grade

    def grade(*args):
        return paired_grade(original_grade, *args)

    with patch.object(previous, "grade", grade):
        previous.main()


if __name__ == "__main__":
    main()
