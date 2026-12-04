"""Score the fixed engineering role at the attested common represented doses."""

from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import matched_source_dose_fp64 as blend_helper
import reduce_behavior
import run_fp64_source_dose as prior_blend
import run_matched_source_dose as baseline
import summarize_feasibility as feasibility
from run_matched_dose_case import native_case


PROTOCOL = "f7346eaa1121be2c44dda14b996a77ddf58022c08cae6cd80affebda8868e2dd"
BLEND_GRADE = "5b8d5ff027b652d23b6cef19ce48ef092a14789acdeed262e74b15f849c334a6"
STUDY = "kam-nq-matched-source-dose-development-v1"
native, fresh, old = baseline.native, baseline.fresh, baseline.old
require, digest = baseline.require, baseline.digest
SEEDS, ARMS, AGES = baseline.SEEDS, baseline.ARMS, baseline.AGES


def admit(args):
    native.signed(args.behavior_protocol, PROTOCOL, bytes_out=False)
    native.signed(args.root / "model" / "tokenizer_config.json", native.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    native.owner_dir(args.blend_root)
    physical = native.read_json(args.blend_result, BLEND_GRADE, private=True)
    require(physical["grade_job_id"] == "54181063"
            and physical["blend_protocol_sha256"] == prior_blend.PROTOCOL
            and physical["blend_helper_sha256"] == prior_blend.BLEND
            and physical["engineering_materialization_sha256"] == baseline.ENGINEERING
            and physical["blend_geometry"]["geometry_advance"] is True
            and physical["blend_geometry"]["joint_feasible_articles"] == 16
            and physical["blend_geometry"]["joint_feasible_by_band"] == {"2k-4k": 8, "4k-8k": 8}
            and physical["logits_scored"] is False and physical["held_role_opened"] is False,
            "the exact native dose-feasibility result is required")
    context, material, _ = prior_blend.admit(args)
    return context, material, physical


def binding(args, context, material):
    names = baseline.binding(args, context, material)
    names.pop("edited_model_forwards")
    return {**names, "study": STUDY, "behavior_protocol_sha256": PROTOCOL,
            "blend_gate_sha256": BLEND_GRADE, "blend_helper_sha256": prior_blend.BLEND,
            "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256,
            "logits_scored": True, "held_role_opened": False,
            "treatment_forwards_per_fit": 16 * 16 * len(ARMS) * len(AGES),
            "self_copy_controls_per_fit": 2 * 16 * len(ARMS) * len(AGES)}


def physical_reference(args, physical, seed):
    expected = physical["seed_jobs"][str(seed)]
    folder = args.blend_root / f"blend-seed-{seed}"
    native.owner_dir(folder)
    execution = native.read_json(folder / "execution.safe.json", expected["execution_sha256"], private=True)
    fresh.check_execution({key: execution[key] for key in ("seed", "job_id", "private_sha256", "safe_sha256")},
                          {"seed": seed, "job_id": expected["gpu_job_id"], "private_sha256": expected["private_sha256"],
                           "safe_sha256": expected["safe_sha256"]})
    return native.read_json(folder / "geometry.private.json", expected["private_sha256"], private=True)


def exact_targets(records):
    targets = []
    for record in records:
        cells = feasibility.bank_cells(record, 4096)
        lengths, issues = feasibility.full_rays(cells, None)
        require(not issues and len(lengths) == 32, "the registered positive outgoing endpoints must all replay")
        minimum = min(lengths.values())
        targets.append({dose: fraction * minimum for dose, fraction in feasibility.FRACTIONS.items()})
    return targets


def score_seed(args, context, material, physical):
    require(args.seed in SEEDS and args.state is None, "one fixed fit seed required")
    output = args.output_root / f"behavior-seed-{args.seed}"
    require(not os.path.lexists(output), "the new seed output must be unused")
    reference = physical_reference(args, physical, args.seed)
    banks = baseline.captured_records(args, context, material)
    with patch.object(feasibility, "helper", blend_helper):
        replay, _ = feasibility.summarize_seed(banks, args.seed, protocol_sha256=baseline.PROTOCOL,
                                               role_sha256=baseline.ENGINEERING, helper_sha256=prior_blend.BLEND)
    require(replay == reference and all(row["accepted"] for row in replay["rows"]),
            "the original binary64 engineering decisions must replay exactly before any scores")
    targets = exact_targets(banks)
    cases = fresh.read_cases(args.engineering_dir, context.source, material)
    extrema = set(fresh.development.extremes(cases))
    records = {}
    for arm in ARMS:
        for age in AGES:
            label = f"{arm}:{age}"
            with baseline.previous.native_model(args, context, (args.seed, arm, age)) as runtime:
                records[label] = [
                    native_case(*runtime, case, index, dose, expected_banks=captured["banks"][arm][age],
                                canary=index in extrema)
                    for index, (case, dose, captured) in enumerate(zip(cases, targets, banks, strict=True))
                ]
            del runtime
    checkpoint_pins = {f"{arm}:{age}": baseline.previous.checkpoint(context, (args.seed, arm, age))
                       for arm in ARMS for age in AGES}
    meta = {**binding(args, context, material), "seed": args.seed, "job_id": args.job_id,
            "checkpoints": checkpoint_pins, "geometry_admission_replayed_exact": True}
    with TemporaryDirectory(prefix=".dose-behavior-", dir=args.output_root) as scratch:
        prepared = Path(scratch) / "verified"
        prepared.mkdir(mode=0o700)
        native.write_once(prepared / "scores.private.json", {**meta, "scores": records})
        native.write_once(prepared / "execution.safe.json",
                          {**meta, "score_sha256": digest(prepared / "scores.private.json")})
        os.rename(prepared, output)
    return output / "execution.safe.json"


def grade(args, context, material, physical):
    require(args.seed is None and args.state is not None and len(args.state) == len(SEEDS),
            "three complete fixed-fit scores needed")
    common = binding(args, context, material)
    states, tapes, jobs = {}, {}, set()
    state_labels = {f"{arm}:{age}" for arm in ARMS for age in AGES}
    for seed_text, job, execution_sha, score_sha in args.state:
        require(seed_text in tuple(map(str, SEEDS)), "an unknown fit was supplied")
        seed = int(seed_text)
        require(seed not in tapes and old.job_id(job) and job not in jobs and job != args.job_id
                and all(map(old.pin, (execution_sha, score_sha))), "seed job or digest identity is missing or duplicated")
        jobs.add(job)
        folder = args.output_root / f"behavior-seed-{seed}"
        native.owner_dir(folder)
        expected = {**common, "seed": seed, "job_id": job, "geometry_admission_replayed_exact": True,
                    "checkpoints": {f"{arm}:{age}": baseline.previous.checkpoint(context, (seed, arm, age))
                                    for arm in ARMS for age in AGES}}
        receipt = native.read_json(folder / "execution.safe.json", execution_sha, private=True)
        fresh.check_execution(receipt, {**expected, "score_sha256": score_sha})
        tapes[seed] = folder, score_sha, expected
        states[str(seed)] = {"gpu_job_id": job, "execution_sha256": execution_sha, "score_sha256": score_sha}
    records = {}
    for seed in SEEDS:
        folder, score_sha, expected = tapes[seed]
        tape = native.read_json(folder / "scores.private.json", score_sha, private=True)
        require(set(tape) == {*expected, "scores"} and {key: tape[key] for key in expected} == expected
                and set(tape["scores"]) == state_labels,
                "score tape header differs from its authenticated execution")
        records[seed] = {(arm, age): tape["scores"][f"{arm}:{age}"] for arm in ARMS for age in AGES}
    cases = fresh.read_cases(args.engineering_dir, context.source, material)
    roster = [{"id": case.row["id"], "width": case.row["prompt_width"], "native_width": case.width}
              for case in cases]
    result = reduce_behavior.analyze(records, roster)
    output = args.output_root / f"behavior-development-{args.job_id}.safe.json"
    native.write_once(output, {**common, "grade_job_id": args.job_id, "seed_jobs": states,
                               "individual_scores_exported": False, "analysis": result})
    return output


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    cli = ArgumentParser(description=__doc__)
    for name in ("stage", "component-stage", "output-root", "branch", "component-prospect", "fresh-result",
                 "fresh-protocol", "source-protocol", "source-receipt", "fit-authority", "engineering-dir",
                 "root", "work", "protocol", "component-grade", "blend-protocol", "legacy-root", "prior-dose-grade",
                 "behavior-protocol", "blend-result", "blend-root"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("component-source-sha256", "branch-sha256", "dose-stage-sha256", "job-id"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--phase", choices=("score", "grade"), required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--state", action="append", nargs=4)
    args = cli.parse_args()
    require(old.job_id(args.job_id) and old.pin(args.dose_stage_sha256), "bad development run identifier")
    context, material, physical = admit(args)
    output = (score_seed if args.phase == "score" else grade)(args, context, material, physical)
    print(digest(output), output.name, flush=True)


if __name__ == "__main__":
    main()
