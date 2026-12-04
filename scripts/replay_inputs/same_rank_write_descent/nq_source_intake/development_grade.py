"""Grade the complete native development trajectories without opening source examples."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from development_score import STUDY as SCORE_STUDY, read_json
from development_seal import STUDY as SEAL_STUDY, completed_jobs
from grade_development import AGES, BASES, FITS, ROUTES, SHAPE, grade
from native_learning import HEX, JOB, require
from native_rank_commission import write_once


def reduce_tapes(tapes):
    dense = np.empty(SHAPE, dtype=np.float64)
    original, roster = None, None
    for si, seed in enumerate(FITS):
        for ri, route in enumerate(ROUTES):
            records = tapes[f"{seed}-{route}"]
            require(type(records) is list and len(records) == 16, "development roster is incomplete")
            pairs = [(row["id"], row["width_band"]) for row in records]
            require(len({item[0] for item in pairs}) == 16 and all(
                type(row) is dict and set(row) == {"id", "width_band", "untouched", "fitted"}
                and type(row["id"]) is str and HEX.fullmatch(row["id"])
                and type(row["fitted"]) is dict and set(row["fitted"]) == set(BASES) for row in records),
                "native tape lost an opaque case or fixed basis")
            scores = np.asarray([row["untouched"] for row in records], dtype=np.float64)
            require(scores.shape == (16, 3) and np.isfinite(scores).all() and (scores >= 0.).all(),
                    "untouched Llama score tape is incomplete")
            if roster is None:
                original, roster = scores, pairs
            else:
                require(pairs == roster and np.array_equal(scores, original),
                        "the exact untouched reader or development case order changed between fits")
            for bi, name in enumerate(BASES):
                dense[:, si, ri, bi] = np.asarray([row["fitted"][name] for row in records], dtype=np.float64)
    return {"untouched_nll_by_view": np.mean(original, axis=0).tolist(),
            "analysis": grade(dense, [member[1] for member in roster])}


def complete(args):
    seal = read_json(args.training_seal, args.training_seal_sha256)
    require(seal["study"] == SEAL_STUDY and seal["independent_holdout_opened"] is False
            and seal["development_orientation_opened"] is False and seal["model_run"] is False,
            "score grade must match the original complete training seal")
    registry = read_json(args.registry, args.registry_sha256)
    require(set(registry) == {"study", "training_seal_sha256", "workers"}
            and registry["study"] == "kam-nq-native-development-jobs-v1"
            and registry["training_seal_sha256"] == args.training_seal_sha256
            and set(registry["workers"]) == set(seal["groups"]) == {f"{seed}-{route}" for seed in FITS for route in ROUTES},
            "all six frozen-route development workers are required")
    workers = registry["workers"]
    require(all(type(item) is dict and set(item) == {"job_id", "execution_sha256"}
                and type(item["job_id"]) is str and JOB.fullmatch(item["job_id"]) for item in workers.values()),
            "each worker requires an exact scheduler identity and receipt")
    jobs = {item["job_id"] for item in workers.values()}
    require(len(jobs) == 6, "the six development workers must be separately accounted")
    raw = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(sorted(jobs)), "-o",
                          "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"], check=True,
                         capture_output=True, text=True).stdout
    completed_jobs(raw, jobs)
    tapes = {}
    for seed in FITS:
        for route in ROUTES:
            key = f"{seed}-{route}"
            item = workers[key]
            directory = args.score_root / f"score-{key}-{item['job_id']}"
            receipt = read_json(directory / "execution.safe.json", item["execution_sha256"])
            require(receipt["study"] == SCORE_STUDY and receipt["job_id"] == item["job_id"]
                    and receipt["seed"] == seed and receipt["route"] == route and receipt["articles"] == 16
                    and receipt["ages"] == list(AGES) and receipt["bases"] == list(BASES)
                    and receipt["training_seal_sha256"] == args.training_seal_sha256
                    and receipt["development_protocol_sha256"] == seal["development_protocol_sha256"]
                    and receipt["old_checkpoint_sha256"] == seal["groups"][key]["archived_parent_sha256"]
                    and receipt["exact_stock_words_in_all_bases"] is True
                    and receipt["individual_scores_exported"] is False and receipt["independent_holdout_opened"] is False,
                    "native development worker lineage differs from the common seal")
            tape = read_json(directory / "scores.private.json", receipt["tape_sha256"])
            require({name: value for name, value in tape.items() if name != "records"} ==
                    {name: value for name, value in receipt.items() if name != "tape_sha256"},
                    "native execution metadata differs from the protected tape")
            tapes[key] = tape["records"]
    return {"study": "kam-nq-complete-native-development-grade-v1", **reduce_tapes(tapes),
            "development_protocol_sha256": seal["development_protocol_sha256"],
            "training_seal_sha256": args.training_seal_sha256, "worker_receipt_sha256_by_condition": workers,
            "individual_scores_exported": False, "independent_holdout_opened": False}


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("training-seal", "registry", "score-root", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("training-seal-sha256", "registry-sha256"):
        cli.add_argument(f"--{name}", required=True)
    args = cli.parse_args()
    job = os.environ.get("SLURM_JOB_ID", "")
    require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-default" and not os.environ.get("SLURM_JOB_GPUS")
            and JOB.fullmatch(job), "native developmental scores must be graded on an independent CPU job")
    value = complete(args) | {"grade_job": job}
    print(write_once(args.out, value), args.out.name)


if __name__ == "__main__":
    main()
