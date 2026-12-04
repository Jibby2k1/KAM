"""Replay the old geometry and compare a binary64 interpolation on identical endpoints."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import matched_source_dose_fp64 as blend
from reduce_feasibility import reduce_seed_reports
import run_matched_source_dose as baseline
import summarize_feasibility as summary


PROTOCOL = "5d1c2fbbd60482dc120c52a1080787eae013b9e2f3cdaaba239eecb2f33593f9"
BLEND = "87b28fd27d3c3a0acefeb2b3405d6cdbff75a84f512b782a28fbcb4212836a93"
PRIOR_GRADE = "f52ee970e49deaa0638e98820d45c3a3ec16c1a8cd22da5975fa9a1a05104581"
STUDY = "kam-nq-matched-source-dose-endpoint-blend-v1"
native, fresh, old = baseline.native, baseline.fresh, baseline.old
require, digest = baseline.require, baseline.digest
SEEDS = baseline.SEEDS


def admit(args):
    native.signed(args.blend_protocol, PROTOCOL, bytes_out=False)
    native.signed(Path(blend.__file__), BLEND, bytes_out=False)
    native.owner_dir(args.legacy_root)
    former = native.read_json(args.prior_dose_grade, PRIOR_GRADE, private=True)
    require(former["grade_job_id"] == "54179009" and former["protocol_sha256"] == baseline.PROTOCOL
            and former["dose_helper_sha256"] == baseline.HELPER
            and former["engineering_materialization_sha256"] == baseline.ENGINEERING
            and former["geometry"]["joint_feasible_articles"] == 7
            and former["geometry"]["joint_feasible_by_band"] == {"2k-4k": 4, "4k-8k": 3}
            and former["geometry"]["geometry_advance"] is False
            and former["geometry"]["confirmation_role_opened"] is False
            and former["geometry"]["model_scored"] is False, "the exact old geometry miss is required")
    context, material = baseline.admitted(args)
    return context, material, former


def common(args, context, material):
    base = baseline.binding(args, context, material)
    return {**base, "study": STUDY, "blend_protocol_sha256": PROTOCOL, "blend_helper_sha256": BLEND,
            "prior_dose_grade_sha256": PRIOR_GRADE}


def prior_files(args, former, seed):
    expected = former["seed_jobs"][str(seed)]
    folder = args.legacy_root / f"dose-seed-{seed}"
    native.owner_dir(folder)
    receipt = native.read_json(folder / "execution.safe.json", expected["execution_sha256"], private=True)
    fresh.check_execution({key: receipt[key] for key in ("seed", "job_id", "private_sha256", "safe_sha256")},
                          {"seed": seed, "job_id": expected["gpu_job_id"], "private_sha256": expected["private_sha256"],
                           "safe_sha256": expected["safe_sha256"]})
    return (native.read_json(folder / "geometry.private.json", expected["private_sha256"], private=True),
            native.read_json(folder / "geometry.safe.json", expected["safe_sha256"], private=True))


def capture(args, context, material, former):
    require(args.seed in SEEDS and args.state is None, "one frozen seed needed")
    output = args.output_root / f"blend-seed-{args.seed}"
    require(not os.path.lexists(output), "seed receipt destination already exists")
    previous_private, previous_safe = prior_files(args, former, args.seed)
    records = baseline.captured_records(args, context, material)
    shared = {"protocol_sha256": baseline.PROTOCOL, "role_sha256": baseline.ENGINEERING}
    legacy_private, legacy_safe = summary.summarize_seed(records, args.seed, **shared, helper_sha256=baseline.HELPER)
    require(legacy_private == previous_private, "legacy FP32 admission and width order did not replay exactly")
    with patch.object(summary, "helper", blend):
        private, safe = summary.summarize_seed(records, args.seed, **shared, helper_sha256=BLEND)
    require(legacy_safe["roster_sha256"] == safe["roster_sha256"], "geometry method changed the role order")
    checkpoints = {f"{arm}:{age}": baseline.previous.checkpoint(context, (args.seed, arm, age))
                   for arm in baseline.ARMS for age in baseline.AGES}
    with TemporaryDirectory(prefix=".blend-seed-", dir=args.output_root) as scratch:
        prepared = Path(scratch) / "verified"
        prepared.mkdir(mode=0o700)
        native.write_once(prepared / "geometry.private.json", private)
        native.write_once(prepared / "geometry.safe.json", safe)
        native.write_once(prepared / "execution.safe.json",
                          {**common(args, context, material), "seed": args.seed, "job_id": args.job_id,
                           "checkpoints": checkpoints, "standard_prefix_captures": 128,
                           "legacy_admission_and_roster_exact": True,
                           "legacy_safe_bytes_replayed": legacy_safe == previous_safe,
                           "private_sha256": digest(prepared / "geometry.private.json"),
                           "safe_sha256": digest(prepared / "geometry.safe.json")})
        os.rename(prepared, output)
    return output / "execution.safe.json"


def decisions(reports):
    return [all(report["rows"][i]["accepted"] for report in reports) for i in range(16)]


def grade(args, context, material, former):
    require(args.seed is None and args.state is not None and len(args.state) == len(SEEDS), "three seed commitments required")
    all_states, jobs, admitted = {}, set(), {}
    earlier = {row["gpu_job_id"] for row in former["seed_jobs"].values()}
    for seed_text, job, execution_sha, private_sha, safe_sha in args.state:
        require(seed_text in tuple(map(str, SEEDS)), "unknown fixed seed")
        seed = int(seed_text)
        require(seed not in admitted and old.job_id(job) and job not in jobs | earlier | {args.job_id}
                and all(map(old.pin, (execution_sha, private_sha, safe_sha))), "invalid or repeated run commitment")
        jobs.add(job)
        folder = args.output_root / f"blend-seed-{seed}"
        native.owner_dir(folder)
        execution = native.read_json(folder / "execution.safe.json", execution_sha, private=True)
        legacy_exact = execution["legacy_safe_bytes_replayed"]
        require(type(legacy_exact) is bool, "legacy scientific replay flag malformed")
        expected = {**common(args, context, material), "seed": seed, "job_id": job,
                    "checkpoints": {f"{arm}:{age}": baseline.previous.checkpoint(context, (seed, arm, age))
                                    for arm in baseline.ARMS for age in baseline.AGES},
                    "standard_prefix_captures": 128, "legacy_admission_and_roster_exact": True,
                    "legacy_safe_bytes_replayed": legacy_exact, "private_sha256": private_sha, "safe_sha256": safe_sha}
        fresh.check_execution(execution, expected)
        admitted[seed] = (folder, private_sha, safe_sha)
        all_states[str(seed)] = {"gpu_job_id": job, "execution_sha256": execution_sha, "private_sha256": private_sha,
                                 "safe_sha256": safe_sha, "legacy_safe_bytes_replayed": legacy_exact}
    reports, reference_private = [], []
    for seed in SEEDS:
        folder, private_sha, safe_sha = admitted[seed]
        private = native.read_json(folder / "geometry.private.json", private_sha, private=True)
        safe = native.read_json(folder / "geometry.safe.json", safe_sha, private=True)
        reports.append((seed, private, private_sha, safe, safe_sha))
        reference_private.append(prior_files(args, former, seed)[0])
    result = reduce_seed_reports(reports, protocol_sha256=baseline.PROTOCOL, role_sha256=baseline.ENGINEERING,
                                 helper_sha256=BLEND)
    require(result["engineering_roster_sha256"] == former["geometry"]["engineering_roster_sha256"],
            "both recipes must cover the same ordered engineering articles")
    old_pass, new_pass = decisions(reference_private), decisions([row[1] for row in reports])
    labels = {(False, False): "both_fail", (False, True): "blend_only", (True, False): "legacy_only",
              (True, True): "both_pass"}
    transitions = dict.fromkeys(labels.values(), 0)
    transitions.update(Counter(labels[pair] for pair in zip(old_pass, new_pass, strict=True)))
    require(sum(old_pass) == 7 and sum(new_pass) == result["joint_feasible_articles"], "paired feasibility count mismatch")
    output = args.output_root / f"blend-engineering-{args.job_id}.safe.json"
    native.write_once(output, {**common(args, context, material), "grade_job_id": args.job_id, "seed_jobs": all_states,
                               "legacy_joint_feasible_articles": sum(old_pass), "paired_transitions": transitions,
                               "blend_geometry": result})
    return output


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    cli = ArgumentParser(description=__doc__)
    for name in ("stage", "component-stage", "output-root", "branch", "component-prospect", "fresh-result",
                 "fresh-protocol", "source-protocol", "source-receipt", "fit-authority", "engineering-dir",
                 "root", "work", "protocol", "component-grade", "blend-protocol", "legacy-root", "prior-dose-grade"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("component-source-sha256", "branch-sha256", "dose-stage-sha256", "job-id"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--phase", choices=("capture", "grade"), required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--state", action="append", nargs=5)
    args = cli.parse_args()
    require(old.job_id(args.job_id) and old.pin(args.dose_stage_sha256), "bad study run identifier")
    context, material, former = admit(args)
    output = (capture if args.phase == "capture" else grade)(args, context, material, former)
    print(digest(output), output.name, flush=True)


if __name__ == "__main__":
    main()
