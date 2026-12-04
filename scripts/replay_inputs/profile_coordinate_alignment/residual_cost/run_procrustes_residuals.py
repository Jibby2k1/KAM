"""Owner-only replay of frozen held coordinate alignment and its signed-error decomposition."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import importlib
import json
import os
from pathlib import Path
import re
import stat
import sys


PUBLISHED_SHA256 = "3b26ad8dd104b6989779e3156ab8304e325d50c87879c467c830f8852a323493"
OLD_STAGE_SHA256 = "b18577b30086dc5f3f126d86d84bbe0500eb0f7abc4a68b838942e42eb6488a5"
OLD_PROTOCOL_SHA256 = "ad7bc944fbdbc18dd9af1daf2a77b8f0dd48f175774a957cdf2667f949e2dcdd"
OLD_STUDY = "kam-held-evidence-profile-coordinate-procrustes-v1"
FILES = {"PROSPECT.md", "procrustes_residuals.py", "run_procrustes_residuals.py"}
SOURCES = ("hotpot", "twowiki")
STUDY = "kam-held-profile-procrustes-residual-cost-v1"
OUT = "held-alignment-residuals.safe.json"
HEX = re.compile(r"[0-9a-f]{64}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def owner_dir(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "expected an owner-only ordinary directory")


def read_sealed(path, pin, limit, *, private=True):
    require(type(pin) is str and HEX.fullmatch(pin) is not None, "a separately committed SHA-256 is required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit and
                (not private or (info.st_uid == os.geteuid() and not info.st_mode & 0o077)),
                "sealed source is not an ordinary bounded file with expected custody")
        raw = stream.read(limit + 1)
    require(len(raw) == info.st_size and sha256(raw).hexdigest() == pin, "sealed source did not match exact bytes")
    return raw


def manifest(path, pin):
    entries = {}
    for raw in read_sealed(path, pin, 8192).decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_./-]+)", raw)
        require(match is not None, "invalid manifest digest line")
        digest, name = match.groups()
        require(name not in entries and Path(name).as_posix() == name and not Path(name).is_absolute()
                and ".." not in Path(name).parts, "unexpected or duplicated manifest path")
        entries[name] = digest
    return entries


def stage_import(name, expected):
    loaded = importlib.import_module(name)
    require(Path(loaded.__file__).resolve() == expected.resolve(), "a runtime module was imported outside its sealed stage")
    return loaded


def verify_new_stage(stage, stage_sha, prospect_sha):
    owner_dir(stage)
    entries = manifest(stage / "SOURCE.sha256", stage_sha)
    require(set(entries) == FILES and entries["PROSPECT.md"] == prospect_sha,
            "new code manifest or independent prospect commitment differs")
    for name, pin in entries.items():
        read_sealed(stage / name, pin, 2**20)
    require(Path(__file__).resolve() == (stage / "run_procrustes_residuals.py").resolve(),
            "the launcher is not running its sealed stage source")
    return entries


def verify_and_import_prior(stage, released):
    owner_dir(stage)
    old_entries = manifest(stage / "SOURCE.sha256", OLD_STAGE_SHA256)
    require("stage_contract.py" in old_entries and old_entries.get("PROTOCOL.md") == OLD_PROTOCOL_SHA256,
            "the original stage does not pin its verifier and protocol")
    read_sealed(stage / "stage_contract.py", old_entries["stage_contract.py"], 2**20)
    sys.path[:0] = [str(stage), str(stage / "authority")]
    verifier = stage_import("stage_contract", stage / "stage_contract.py")
    entries = verifier.verify_stage(stage, OLD_STAGE_SHA256, OLD_PROTOCOL_SHA256)
    require(entries == old_entries and released["loader_sha256"] == entries["owner_profiles.py"]
            and released["analysis_sha256"] == entries["coordinate_procrustes.py"],
            "the published receipt does not describe the exact verified original runtime")
    alignment = stage_import("coordinate_procrustes", stage / "coordinate_procrustes.py")
    owner = stage_import("owner_profiles", stage / "owner_profiles.py")
    grader = stage_import("grade_coordinate_procrustes", stage / "grade_coordinate_procrustes.py")
    native = stage_import("native_contract", stage / "authority/native_contract.py")
    return alignment, owner, grader, native, entries


def run(args):
    entries = verify_new_stage(args.stage, args.stage_sha256, args.prospect_sha256)
    owner_dir(args.out.parent)
    require(all(not os.environ.get(name) for name in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS"))
            and all(os.environ.get(name, "") in ("", "0") for name in
                    ("SLURM_GPUS_ON_NODE", "SLURM_GPUS", "SLURM_GPUS_PER_NODE", "SLURM_GPUS_PER_TASK")),
            "the registered replay requires a CPU-only allocation")
    job = os.environ.get("SLURM_JOB_ID", "")
    require(re.fullmatch(r"[1-9][0-9]*", job) is not None and args.out.name == OUT
            and args.out.parent.parent.resolve() == args.stage.resolve() and args.out.parent.name == f"release-{job}"
            and args.stage.resolve() != args.prior_stage.resolve() and not os.path.lexists(args.out),
            "the fresh owner-only CPU release path or scheduler identity differs")
    raw = read_sealed(args.published, PUBLISHED_SHA256, 2**20, private=False)
    ancestor = json.loads(raw)
    require(ancestor["study"] == OLD_STUDY and ancestor["stage_sha256"] == OLD_STAGE_SHA256
            and ancestor["protocol_sha256"] == OLD_PROTOCOL_SHA256 and ancestor["comparisons_reported"] == 72
            and set(ancestor["sources"]) == set(SOURCES) and ancestor["model_outputs_or_labels_opened"] is False,
            "the public geometry-only alignment authority differs")
    sys.path.insert(0, str(args.stage))
    core = stage_import("procrustes_residuals", args.stage / "procrustes_residuals.py")
    alignment, owner, grader, native, old_entries = verify_and_import_prior(args.prior_stage, ancestor)
    panels = owner.load_frozen_profiles(args.hotpot_projection, args.twowiki_projection, args.prior_stage / "authority")
    recreated = grader.analyze_panels(panels, stage_sha256=OLD_STAGE_SHA256, protocol_sha256=OLD_PROTOCOL_SHA256,
                                     protocol_entries=old_entries)
    require(native.canon(recreated) == raw, "the complete original 72-cell public aggregate did not replay byte for byte")
    sources = {name: core.decompose_panel(panels[name], ancestor["sources"][name], alignment) for name in SOURCES}
    require(all(len(sources[name]["cells"]) == 12 for name in SOURCES), "the complete fixed late roster is required")
    native.write_once(args.out, {
        "study": STUDY, "job_id": job, "prospect_sha256": args.prospect_sha256, "stage_sha256": args.stage_sha256,
        "core_sha256": entries["procrustes_residuals.py"],
        "predecessor_result_sha256": PUBLISHED_SHA256, "predecessor_stage_sha256": OLD_STAGE_SHA256,
        "predecessor_protocol_sha256": OLD_PROTOCOL_SHA256, "predecessor_full_receipt_byte_exact": True,
        "scope": "exact_rationals_of_represented_centered_inputs_and_frozen_map_products",
        "late_cells": 24, "nominal_relative_rank_cut": 1e-8, "model_inference_run": False,
        "model_answer_arrays_opened": False, "profiles_or_per_family_rows_exported": False,
        "gpu_requested": False, "sources": sources,
    })
    with args.out.open("rb") as result:
        return file_digest(result, "sha256").hexdigest()


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("stage", "prior-stage", "published", "hotpot-projection", "twowiki-projection", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("stage-sha256", "prospect-sha256"):
        cli.add_argument(f"--{name}", required=True)
    args = cli.parse_args()
    print(run(args), args.out.name, flush=True)


if __name__ == "__main__":
    main()
