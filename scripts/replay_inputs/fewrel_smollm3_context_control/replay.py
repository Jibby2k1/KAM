#!/usr/bin/env python3
"""Replay the FewRel context-control selection or sealed-score grading on CPU."""
from argparse import ArgumentParser
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from verify_public import ARCHIVE, HERE, NATIVE, REPAIR, SMOLLM3, digest, load, require, verify

ROOT = HERE.parents[2]


def stage(scratch, prior):
    model = scratch / "smollm3_model_preflight"
    native = scratch / "native_prefix_reader"
    wording = native / "prompt_role_repair"
    context = model / "context_control"
    for source, target, files in (
        (SMOLLM3, model, ("replicate.py", "reader-protocol.json", "model-lock.json", "verified-assets.json")),
        (NATIVE, native, ("native.py", "protocol.json")),
        (REPAIR, wording, ("repair.py", "protocol.json", "contexts.json")),
        (HERE, context, ("context_control.py", "protocol.json", "execution-lock.json")),
    ):
        target.mkdir(exist_ok=True)
        for name in files:
            copyfile(source / name, target / name)
    if prior:
        for name in ("native_prefix_reader/native-v1",
                     "native_prefix_reader/prompt_role_repair/fresh-v1",
                     "native_prefix_reader/prompt_role_repair/fresh-v2",
                     "smollm3_model_preflight/two_view_policy"):
            (scratch / name).symlink_to(prior / name, target_is_directory=True)
    return context / "context_control.py"


def run(script, *arguments):
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    subprocess.run([sys.executable, "-B", str(script), *(str(arg) for arg in arguments)],
                   cwd=script.parent, env=env, check=True, stdout=subprocess.DEVNULL)


def verify_input(work):
    seal = ARCHIVE / "input-seal.json"
    require(digest(work / seal.name) == digest(seal), "Original input seal differs")
    require(digest(work / "blind.json") == load(seal)["blind_sha256"], "Original blind panel differs")


def verify_scores(work):
    for name in ("token-replay-seal.json", "score-seal.json"):
        require(digest(work / name) == digest(ARCHIVE / name), f"Original {name} differs")
    require(digest(work / "private-scores.json") == load(ARCHIVE / "score-seal.json")["private_scores_sha256"],
            "Original private score commitment differs")


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for phase, names in {"select": ("source", "model", "work", "prior-root"),
                         "grade": ("source", "work")}.items():
        command = phases.add_parser(phase)
        for name in names:
            command.add_argument(f"--{name}", required=True, type=lambda value: Path(value).expanduser().resolve())
    args = parser.parse_args()
    prior = getattr(args, "prior_root", None)
    model = getattr(args, "model", None)
    for candidate in (args.source, args.work, prior, model):
        require(candidate is None or not candidate.is_relative_to(ROOT),
                "Use external private paths for source, work, model, and prior selections")
    verify()
    plan = load(HERE / "protocol.json")
    require(digest(args.source / "split-manifest.json") == plan["source_manifest_sha256"],
            "Source split commitment differs")
    if args.phase == "select":
        require(not args.work.exists(), "Choose a fresh private selection output")
    else:
        verify_input(args.work)
        verify_scores(args.work)

    with TemporaryDirectory(prefix="kam-fewrel-context-cpu-", dir=args.work.parent) as temp:
        scratch = Path(temp)
        script = stage(scratch, prior)
        common = ("--source", args.source, "--work", args.work)
        if args.phase == "select":
            run(script, "select", *common, "--model", model)
            verify_input(args.work)
            print("Reproduced the exact blind selection and all nine prompt-stream commitments on CPU.")
        else:
            result = scratch / "aggregate.json"
            run(script, "grade", *common, "--output", result)
            observed = digest(result)
            require(observed == digest(ARCHIVE / "aggregate.json"), "Recomputed aggregate differs")
            print(f"Recomputed the registered aggregate byte for byte on CPU. SHA-256 {observed}")


if __name__ == "__main__":
    main()
