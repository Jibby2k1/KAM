"""Read only authenticated model-weight tapes and emit aggregate geometry in owner custody."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import subprocess

import torch

from trajectory_geometry import BASES, ROUTES, SEEDS, from_tensors, require


HEX = re.compile(r"[a-f0-9]{64}", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*", re.ASCII)
TRAIN_SEAL = "kam-nq-native-learning-development-seal-v1"
MEASURE = "kam-nq-native-training-map-geometry-v2"


def unique_fields(pairs):
    output = {}
    for key, value in pairs:
        require(key not in output, "duplicate sealed key")
        output[key] = value
    return output


def read_private(file, digest, *, max_bytes=16 * 1024**2):
    require(type(digest) is str and HEX.fullmatch(digest), "an exact independent hash is required")
    descriptor = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
                and stat.S_IMODE(info.st_mode) == 0o600 and 0 < info.st_size <= max_bytes,
                "tapes and source receipts must be single owner-only regular files")
        output = stream.read(max_bytes + 1)
    require(len(output) == info.st_size and sha256(output).hexdigest() == digest, "exact tape mismatch")
    return output


def load_tape(file, digest):
    return torch.load(BytesIO(read_private(file, digest)), weights_only=True, map_location="cpu")


def tape_path(root, kind, key, job, filename):
    require(type(job) is str and JOB.fullmatch(job), "job identifiers must be raw positive integers")
    stage = root / f"{kind}-{key}-{job}"
    info = stage.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and stat.S_IMODE(info.st_mode) in (0o700, 0o2700), "native job directory changed custody")
    return stage / filename


def check_seal(safe, job):
    names = {f"{seed}-{route}" for seed in SEEDS for route in ROUTES}
    require(safe["study"] == TRAIN_SEAL and safe["seal_job"] == job
            and set(safe["groups"]) == names
            and safe["model_run"] is False and safe["independent_holdout_opened"] is False
            and safe["development_orientation_opened"] is False,
            "a complete score-free native seal is required")
    all_jobs = set()
    for seed in SEEDS:
        odd, silu = (safe["groups"][f"{seed}-{route}"] for route in ROUTES)
        require(odd["archived_parent_sha256"] == silu["archived_parent_sha256"]
                and HEX.fullmatch(odd["archived_parent_sha256"]),
                "both routes of a pair must use the same archived parent")
        for entry in (odd, silu):
            require(set(entry["fits"]) == set(BASES), "sealed candidate roster changed")
            for item in (entry["basis"], *entry["fits"].values()):
                require(type(item["job_id"]) is str and JOB.fullmatch(item["job_id"])
                        and item["job_id"] not in all_jobs, "training job reused between sealed slots")
                all_jobs.add(item["job_id"])


def measure(safe, root, *, width, rank):
    bases, fits = {}, {}
    for seed in SEEDS:
        for route in ROUTES:
            key = f"{seed}-{route}"
            sealed = safe["groups"][key]
            source = sealed["basis"]
            basis_file = tape_path(root, "basis", key, source["job_id"], "bases.private.pt")
            bases[seed, route] = load_tape(basis_file, source["basis_tape_sha256"])
            for candidate in BASES:
                receipt = sealed["fits"][candidate]
                destination = tape_path(root, "fit", f"{key}-{candidate}", receipt["job_id"],
                                        "coefficients.private.pt")
                fits[seed, route, candidate] = load_tape(destination, receipt["checkpoint_tape_sha256"])
    return from_tensors(bases, fits, width=width, rank=rank)


def accounted_seal(job):
    value = subprocess.run(["sacct", "-X", "-n", "-P", "-j", job, "-o",
                            "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"],
                           check=True, capture_output=True, text=True)
    records = [line.split("|") for line in value.stdout.splitlines() if line.split("|", 1)[0] == job]
    require(len(records) == 1 and records[0][1:5] == ["COMPLETED", "0:0", "uf-dsi", "hpg-default"]
            and "gres/gpu" not in records[0][5], "seal job did not complete in the registered CPU scope")


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--seal-job", required=True)
    cli.add_argument("--seal-sha256", required=True)
    cli.add_argument("--protocol-sha256", required=True)
    cli.add_argument("--source-sha256", required=True)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    run_job = os.environ.get("SLURM_JOB_ID", "")
    require(JOB.fullmatch(run_job) and JOB.fullmatch(args.seal_job) and HEX.fullmatch(args.protocol_sha256)
            and HEX.fullmatch(args.source_sha256) and os.getenv("SLURM_JOB_PARTITION") == "hpg-default"
            and os.getenv("SLURM_JOB_ACCOUNT") == "uf-dsi" and not os.getenv("SLURM_JOB_GPUS"),
            "run requires an owner CPU job and exact study pins")
    base = Path("/blue/uf-dsi") / os.environ["USER"]
    require(args.root == base / "kam_nq_write_native_training_map_geometry_v2", "unexpected geometry stage")
    sealed_root = base / "kam_nq_write_native_development_results_v1"
    result_root = args.root / "results"
    for folder in (args.root, result_root, sealed_root):
        mode = folder.lstat()
        require(stat.S_ISDIR(mode.st_mode) and mode.st_uid == os.geteuid()
                and stat.S_IMODE(mode.st_mode) in (0o700, 0o2700), "required owner-only result directory")
    accounted_seal(args.seal_job)
    safe = json.loads(read_private(sealed_root / f"seal-{args.seal_job}.safe.json", args.seal_sha256),
                      object_pairs_hook=unique_fields)
    check_seal(safe, args.seal_job)
    sections = measure(safe, base / "kam_nq_write_native_learning_results_v1", width=4096, rank=64)
    output = {"study": MEASURE, "job_id": run_job, "source_sha256": args.source_sha256,
              "geometry_protocol_sha256": args.protocol_sha256, "training_seal_job": args.seal_job,
              "training_seal_sha256": args.seal_sha256, "model_run": False, "source_examples_opened": False,
              "development_scores_opened": False, "independent_holdout_opened": False,
              "geometry": "FP64 conceptual additive map of stored bases and FP32 coefficients",
              "seeds": sections}
    raw = (json.dumps(output, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    file = result_root / f"geometry-{run_job}.safe.json"
    with file.open("xb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    print(sha256(raw).hexdigest(), file.name)


if __name__ == "__main__":
    main()
