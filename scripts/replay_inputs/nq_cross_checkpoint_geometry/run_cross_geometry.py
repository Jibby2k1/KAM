"""Observe native NQ source directions and their rounding without scoring an answer."""

import os
from pathlib import Path
from unittest.mock import patch

import capture_native_endpoints as frozen
import cross_checkpoint_directions
import matched_source_dose_fp64 as blend
import preadd_rounding
import run_matched_dose_development as previous
import summarize_feasibility as feasibility


STUDY = "kam-nq-source-cross-checkpoint-geometry-v1"
PROSPECT = "806c77ccfd715945b4f0af4ef2e1d54af15a3b981ba7fe739f60143256a2bd42"
BEHAVIOR_STAGE = "c47612bf934a27ce429ab213e92e2116f667ecb9d000f58a85a6a76db38d4f57"
BEHAVIOR_GRADE = "05561f7860c20c479deb148d870f0aaa96853e3194462975ffa7f5d5ff5afa8b"


def capture_with_preadd(runtime, inputs, *, device="cuda", hidden=frozen.HIDDEN):
    """Use the frozen capture unchanged, with matching pre-add snapshots in memory."""
    raw = {}
    stock_prefix = frozen._forward_once

    def record_prefix(*args, **kwargs):
        observation = stock_prefix(*args, **kwargs)
        host = frozen.HOSTS[len(raw)]
        raw[host] = (observation.incoming.cpu(), observation.up.cpu())
        return observation

    with patch.object(frozen, "_forward_once", record_prefix):
        endpoints = frozen.capture_native_endpoints(*runtime, inputs, device=device, hidden=hidden)
    frozen.require(tuple(raw) == frozen.HOSTS, "the exact two original native hosts must replay")
    preadd = {}
    for group in frozen.GROUPS:
        _, local = inputs.positions.within(group)
        preadd[group] = {
            host: {"x": frozen.select_rows(incoming, local).squeeze(0), "u": frozen.select_rows(up, local).squeeze(0)}
            for host, (incoming, up) in raw.items()
        }
    return endpoints, preadd


def capture_seed(args, context, material, physical):
    native, baseline, require = previous.native, previous.baseline, previous.require
    stage = Path(os.environ["KAM_NQ_CROSS_STAGE"])
    output_root = Path(os.environ["KAM_NQ_CROSS_OUTPUT"])
    stage_pin = os.environ["KAM_NQ_CROSS_STAGE_SHA256"]
    native.owner_dir(stage)
    native.owner_dir(output_root)
    native.signed(stage / "SOURCE.sha256", stage_pin, bytes_out=False)
    native.signed(stage / "PROSPECT.md", PROSPECT, bytes_out=False)
    require(args.dose_stage_sha256 == BEHAVIOR_STAGE and args.seed in previous.SEEDS and args.state is None,
            "expected the frozen behavior ancestry and exact original fit")
    grade = args.output_root / "behavior-development-54207033.safe.json"
    native.signed(grade, BEHAVIOR_GRADE, private=True, bytes_out=False)
    cases = previous.fresh.read_cases(args.engineering_dir, context.source, material)
    require(len(cases) == 16, "all sixteen original engineering articles are needed")
    inputs = [frozen.project_engineering_case(case, material, ordinal=index) for index, case in enumerate(cases)]
    records = [{"id": case.row["id"], "width": case.row["prompt_width"],
                "banks": {arm: {} for arm in previous.ARMS}, "preadd": {arm: {} for arm in previous.ARMS}}
               for case in cases]
    for arm in previous.ARMS:
        for age in previous.AGES:
            with baseline.previous.native_model(args, context, (args.seed, arm, age)) as runtime:
                for item, panel in zip(records, inputs, strict=True):
                    endpoints, preadd = capture_with_preadd(runtime, panel)
                    previous.fresh.check_execution(endpoints.checks, {
                        "stock_boundary_forwards": 2, "edited_forwards": 0, "answer_head_calls": 0,
                        "downstream_blocks_executed": 0, "same_host_diagonals_bitwise": True,
                        "cpu_device_corners_bitwise": True, "unaltered_native_input_shape_and_words": True,
                    })
                    item["banks"][arm][age] = endpoints.banks
                    item["preadd"][arm][age] = preadd
            del runtime
    old_records = [{key: item[key] for key in ("id", "width", "banks")} for item in records]
    with patch.object(feasibility, "helper", blend):
        replay, _ = feasibility.summarize_seed(
            old_records, args.seed, protocol_sha256=baseline.PROTOCOL, role_sha256=baseline.ENGINEERING,
            helper_sha256=previous.prior_blend.BLEND,
        )
    require(replay == previous.physical_reference(args, physical, args.seed)
            and all(row["accepted"] for row in replay["rows"]), "original binary64 admission must replay exactly")
    alignment = cross_checkpoint_directions.summarize_seed(old_records, args.seed)
    rounding = preadd_rounding.summarize_rounding(records, args.seed)
    checkpoint_pins = {f"{arm}:{age}": baseline.previous.checkpoint(context, (args.seed, arm, age))
                       for arm in previous.ARMS for age in previous.AGES}
    output = output_root / f"cross-geometry-seed-{args.seed}.safe.json"
    native.write_once(output, {
        **baseline.binding(args, context, material), "study": STUDY, "prospect_sha256": PROSPECT,
        "stage_sha256": stage_pin, "parent_behavior_stage_sha256": BEHAVIOR_STAGE,
        "parent_behavior_aggregate_sha256": BEHAVIOR_GRADE, "job_id": args.job_id, "seed": args.seed,
        "physical_gate_replayed_exact": True, "checkpoints": checkpoint_pins,
        "stock_prefix_forwards": 16 * 4 * 2, "answer_head_calls": 0, "individual_geometry_exported": False,
        "alignment": alignment, "rounding": rounding,
    })
    return output


def reject_grade(*_):
    raise ValueError("this private capture stage exposes only the geometry calculation")


def main():
    with patch.object(previous, "score_seed", capture_seed), patch.object(previous, "grade", reject_grade):
        previous.main()


if __name__ == "__main__":
    main()
