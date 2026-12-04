"""Run or reduce the registered, geometry-only Natural Questions engineering role."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import run_fresh_components as previous
from capture_native_endpoints import capture_native_endpoints, project_engineering_case
from reduce_feasibility import reduce_seed_reports
from summarize_feasibility import summarize_seed


PROTOCOL = "41642a5d5fa6cedd1cf43d114d4a4090fa185d1a19b503213a1bdff2315244d1"
COMPONENT = "df861528b8b3947a9b558e1244d24a01bd9a3b9578d9e044a8a4e80cf986c98a"
ENGINEERING = "5ffb65178de9b49927c1e3f5c89a99538c91d299f5ae5628888841f18bb8616d"
HELPER = "243451aef4525868336082ded88eef2a7a4f3df1532b99b714ed5707505a3ec5"
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 256)
STUDY = "kam-nq-matched-source-dose-engineering-v1"
native, fresh, old = previous.native, previous.fresh, previous.old
require = previous.require


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def admitted(args):
    native.owner_dir(args.output_root)
    native.signed(args.protocol, PROTOCOL, bytes_out=False)
    crossed = native.read_json(args.component_grade, COMPONENT, private=True)
    context = previous.read_context(args)
    require(crossed["branch"] == "focal" and crossed["branch_sha256"] == context.branch_sha
            and crossed["component_source_sha256"] == args.component_source_sha256
            and crossed["fresh_predecessor_result_sha256"] == context.lineage["fresh_predecessor_result_sha256"]
            and crossed["materialization_sha256_by_role"]["engineering"] == ENGINEERING
            and crossed["analysis"]["decision"]["relative_specificity"]["residual_dominant"] is True,
            "the completed crossed source result does not authorize this engineering geometry")
    material = previous.read_material(context, args.engineering_dir, "engineering")
    require(context.branch["materialization_sha256_by_role"]["engineering"] == ENGINEERING,
            "a different source role was supplied")
    return context, material


def binding(args, context, material):
    return {
        "study": STUDY,
        "protocol_sha256": PROTOCOL,
        "stage_sha256": args.dose_stage_sha256,
        "prior_component_result_sha256": COMPONENT,
        "original_source_sha256": context.lineage["source_receipt_sha256"],
        "engineering_materialization_sha256": ENGINEERING,
        "dose_helper_sha256": HELPER,
        "wire_sha256": material["wire_sha256"],
        "ranges_sha256": material["ranges_sha256"],
        "checkpoint_authority_sha256": context.lineage["fit_authority_sha256"],
        "block": 16,
        "states": [[arm, age] for arm in ARMS for age in AGES],
        "logits_scored": False,
        "held_role_opened": False,
        "edited_model_forwards": 0,
    }


def captured_records(args, context, material):
    cases = fresh.read_cases(args.engineering_dir, context.source, material)
    require(len(cases) == 16, "complete fixed engineering cases required")
    inputs = [project_engineering_case(case, material, ordinal=index) for index, case in enumerate(cases)]
    records = [{"id": case.row["id"], "width": case.row["prompt_width"],
                "banks": {arm: {} for arm in ARMS}} for case in cases]
    for arm in ARMS:
        for age in AGES:
            with previous.native_model(args, context, (args.seed, arm, age)) as runtime:
                for record, case_inputs in zip(records, inputs, strict=True):
                    endpoints = capture_native_endpoints(*runtime, case_inputs)
                    fresh.check_execution(endpoints.checks,
                                          {"stock_boundary_forwards": 2, "edited_forwards": 0,
                                           "answer_head_calls": 0, "downstream_blocks_executed": 0,
                                           "same_host_diagonals_bitwise": True,
                                           "cpu_device_corners_bitwise": True,
                                           "unaltered_native_input_shape_and_words": True})
                    record["banks"][arm][age] = endpoints.banks
    return records


def capture(args, context, material):
    require(args.seed in SEEDS and args.state is None, "one explicit frozen seed needed")
    output = args.output_root / f"dose-seed-{args.seed}"
    require(not os.path.lexists(output), "seed receipt destination already exists")
    private, safe = summarize_seed(captured_records(args, context, material), args.seed,
                                   protocol_sha256=PROTOCOL, role_sha256=ENGINEERING, helper_sha256=HELPER)
    checkpoints = {f"{arm}:{age}": previous.checkpoint(context, (args.seed, arm, age))
                   for arm in ARMS for age in AGES}
    with TemporaryDirectory(prefix=".dose-seed-", dir=args.output_root) as scratch:
        prepared = Path(scratch) / "verified"
        prepared.mkdir(mode=0o700)
        native.write_once(prepared / "geometry.private.json", private)
        native.write_once(prepared / "geometry.safe.json", safe)
        native.write_once(prepared / "execution.safe.json",
                          {**binding(args, context, material), "seed": args.seed, "job_id": args.job_id,
                           "checkpoints": checkpoints, "standard_prefix_captures": 128,
                           "private_sha256": digest(prepared / "geometry.private.json"),
                           "safe_sha256": digest(prepared / "geometry.safe.json")})
        os.rename(prepared, output)
    return output / "execution.safe.json"


def grade(args, context, material):
    require(args.seed is None and args.state is not None and len(args.state) == len(SEEDS),
            "three independent completed seed commitments required")
    common = binding(args, context, material)
    receipts, states, jobs = {}, {}, set()
    for seed_text, job, execution_sha, private_sha, safe_sha in args.state:
        require(seed_text in tuple(map(str, SEEDS)), "unknown fixed seed")
        seed = int(seed_text)
        require(seed not in receipts and old.job_id(job) and job not in jobs and job != args.job_id
                and all(map(old.pin, (execution_sha, private_sha, safe_sha))), "invalid or repeated run commitment")
        jobs.add(job)
        folder = args.output_root / f"dose-seed-{seed}"
        native.owner_dir(folder)
        expected = {**common, "seed": seed, "job_id": job,
                    "checkpoints": {f"{arm}:{age}": previous.checkpoint(context, (seed, arm, age))
                                    for arm in ARMS for age in AGES},
                    "standard_prefix_captures": 128, "private_sha256": private_sha, "safe_sha256": safe_sha}
        receipt = native.read_json(folder / "execution.safe.json", execution_sha, private=True)
        fresh.check_execution(receipt, expected)
        receipts[seed] = (folder, expected)
        states[str(seed)] = {"gpu_job_id": job, "execution_sha256": execution_sha,
                             "private_sha256": private_sha, "safe_sha256": safe_sha,
                             "checkpoints": expected["checkpoints"]}
    reports = []
    for seed in SEEDS:
        folder, expected = receipts[seed]
        geometry = native.read_json(folder / "geometry.private.json", expected["private_sha256"], private=True)
        safe = native.read_json(folder / "geometry.safe.json", expected["safe_sha256"], private=True)
        reports.append((seed, geometry, expected["private_sha256"], safe, expected["safe_sha256"]))
    result = reduce_seed_reports(reports, protocol_sha256=PROTOCOL, role_sha256=ENGINEERING, helper_sha256=HELPER)
    output = args.output_root / f"dose-engineering-{args.job_id}.safe.json"
    native.write_once(output, {**common, "grade_job_id": args.job_id, "seed_jobs": states, "geometry": result})
    return output


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    cli = ArgumentParser(description=__doc__)
    for name in ("stage", "component-stage", "output-root", "branch", "component-prospect", "fresh-result",
                 "fresh-protocol", "source-protocol", "source-receipt", "fit-authority", "engineering-dir",
                 "root", "work", "protocol", "component-grade"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("component-source-sha256", "branch-sha256", "dose-stage-sha256", "job-id"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--phase", choices=("capture", "grade"), required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--state", action="append", nargs=5)
    args = cli.parse_args()
    require(old.job_id(args.job_id) and old.pin(args.dose_stage_sha256), "bad study run identifier")
    context, material = admitted(args)
    output = (capture if args.phase == "capture" else grade)(args, context, material)
    print(digest(output), output.name, flush=True)


if __name__ == "__main__":
    main()
