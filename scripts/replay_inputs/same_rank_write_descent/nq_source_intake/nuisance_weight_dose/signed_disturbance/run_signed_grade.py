"""Read the verified NQ scalar tapes inside owner custody for the signed disturbance diagnostic."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

import scoring_role as custody
import grade_owner as owner
from signed_disturbance import aggregate


ORIGINAL_GRADE = "fdc964c5d722d3275412d128fe94ab963bd3eef890d0dbe128eb54e5dc95771d"
DIAGNOSTIC_MEMBERS = {"run_signed_grade.py", "signed_disturbance.py", "fixture_signed_disturbance.py",
                      "signed_grade.sbatch", "PROSPECT.md"}
OWNER_CODE = "c3c812bb0382a4e3ab00d234bb4ce3ba815af6848556202e0e057da47998a215"
STUDY = "kam-nq-protected-finite-response-channels-owner-v1"


def run(args):
    cpu = os.environ.get("SLURM_JOB_ID", "")
    custody.require(custody.JOB.fullmatch(cpu) and os.environ.get("SLURM_JOB_PARTITION") == "hpg-default"
                    and os.environ.get("SLURM_JOB_ACCOUNT") == "uf-dsi" and not os.environ.get("SLURM_JOB_GPUS"),
                    "signed disturbance requires an independent CPU-only job")
    destination = args.stage_manifest.parent.resolve()
    custody.require(Path(__file__).resolve().parent == destination, "the exact separate diagnostic stage is required")
    owner.verify_manifest(args.stage_manifest, args.stage_sha256, DIAGNOSTIC_MEMBERS)
    exact = owner.verify_manifest(args.owner_grade_root / "GRADE.sha256", ORIGINAL_GRADE, owner.GRADE_MEMBERS)
    custody.require(exact["grade_owner.py"] == OWNER_CODE and Path(owner.__file__).resolve().parent == args.owner_grade_root
                    and args.grade_receipt.parent == args.owner_grade_root / "results",
                    "predecessor independent grade stage differs")
    owner.public_bytes(Path(owner.__file__), OWNER_CODE)
    owner.public_bytes(Path(owner.measured.__file__), owner.PURE)
    owner.public_bytes(Path(custody.__file__), owner.ROLE_SOURCE)
    custody.private_directory(args.out.parent)
    custody.require(not os.path.lexists(args.out) and args.out.parent == destination.parent / "results",
                    "signed diagnostic output needs its new scope")

    summary = custody.read_json(args.grade_receipt, args.grade_receipt_sha256, limit=256*1024)
    primary_grade_job = summary["job_id"]
    custody.require(summary["study"] == owner.STUDY and custody.JOB.fullmatch(primary_grade_job)
                    and args.grade_receipt.name == f"grade-{primary_grade_job}.safe.json"
                    and summary["grade_stage_sha256"] == ORIGINAL_GRADE
                    and summary["all_six_tapes_authenticated_before_owner_orientation"] is True
                    and summary["independent_holdout_opened"] is False and summary["individual_records_exported"] is False
                    and summary["evaluation_jobs_sha256"] == args.jobs_sha256,
                    "complete earlier owner grade needs the same exact score registry")
    lines = subprocess.check_output(["sacct", "-nPX", "-j", primary_grade_job, "-o",
                                     "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"], text=True).splitlines()
    custody.require(len(lines) == 1
                    and lines[0].split("|")[:5] == [primary_grade_job, "COMPLETED", "0:0", "uf-dsi", "hpg-default"]
                    and "gres/gpu" not in lines[0].split("|")[5], "earlier grade used a complete approved CPU slot")

    score = args.score_stage.resolve()
    owner.verify_manifest(score / "SCORE.sha256", owner.SCORE_MANIFEST, owner.SCORE_MEMBERS)
    registry = custody.read_json(args.jobs, args.jobs_sha256, limit=128*1024)
    jobs = owner.authorize_registry(registry)
    owner.completed_gpu_jobs(jobs, cpu)
    checkpoints, physics = owner.authority_bindings(args.fit_authority, args.physics)
    scope = score / "evaluation-worker"
    custody.private_directory(scope)
    custody.require({file.name for file in scope.iterdir()}
                    == {"source-release.safe.json", "materialization.safe.json", "targets.private.json",
                        "tokens.private.json", "ranges.private.json"},
                    "evaluation scorer input roster changed")
    release = custody.read_json(scope / "source-release.safe.json", registry["source_release_sha256"], limit=128*1024)
    material_hash = registry["materialization_sha256"]
    material = custody.read_json(scope / "materialization.safe.json", material_hash, limit=128*1024)
    custody.admit_release(release, "evaluation", material, material_hash)
    custody.require(summary["worker_jobs"] == jobs and summary["materialization_sha256"] == material_hash
                    and summary["source_release_sha256"] == registry["source_release_sha256"]
                    and summary["target_packet_sha256"] == release["target_packet_sha256"]
                    and release["target_packet_sha256"] == registry["target_packet_sha256"],
                    "same source and all scorer jobs must agree with the independent grade")
    prior = custody.admit_engineering(release["engineering_registry"], owner.SCORE_MANIFEST, score / "results")
    expected = owner.safe_expected(registry, release, prior)
    receipts, tapes = owner.sealed_workers(score / "results", jobs, expected, checkpoints, physics)
    ordered, stock, edited, untouched, kl = owner.scalar_blocks(receipts, tapes)
    owner.verify_owner_source(scope, args.materialization_root, material, material_hash, release, ordered, receipts)
    analysis = aggregate(stock, edited, untouched, kl, [item[1] for item in ordered])
    return custody.write_once(args.out, {"study": STUDY, "job_id": cpu, "diagnostic_manifest_sha256": args.stage_sha256,
                                       "primary_grade_job_id": primary_grade_job, "primary_grade_sha256": args.grade_receipt_sha256,
                                       "evaluation_jobs_sha256": args.jobs_sha256, "worker_jobs": jobs, "analysis": analysis,
                                       "independent_holdout_opened": False, "individual_records_exported": False})


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("stage-manifest", "owner-grade-root", "grade-receipt", "jobs", "score-stage", "fit-authority",
                 "physics", "materialization-root", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("stage-sha256", "grade-receipt-sha256", "jobs-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    os.umask(0o077)
    args = parser.parse_args()
    try:
        pin = run(args)
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.CalledProcessError) as problem:
        raise SystemExit(f"NQ signed diagnostic stopped ({type(problem).__name__}).") from None
    print(pin, args.out.name)


if __name__ == "__main__":
    main()
