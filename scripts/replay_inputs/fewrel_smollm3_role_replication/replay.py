#!/usr/bin/env python3
"""Replay the sealed FewRel wording experiment in private scratch."""
from argparse import ArgumentParser
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import ARTIFACTS, BASE, PARENT, REPAIR, ROOT, SOURCE, digest, load, require, verify_files


def stage(root):
    experiment = root / "smollm3_model_preflight"
    ancestor = root / "native_prefix_reader"
    wording = ancestor / "prompt_role_repair"
    experiment.mkdir()
    wording.mkdir(parents=True)
    for folder, destination, names in (
        (BASE, experiment, ("replicate.py", "view_diagnosis.py", "reader-protocol.json",
                            "view-protocol.json", "model-lock.json")),
        (PARENT, ancestor, ("native.py", "protocol.json")),
        (REPAIR, wording, ("repair.py", "protocol.json", "contexts.json")),
    ):
        for name in names:
            copyfile(folder / name, destination / name)
    return experiment, ancestor, wording


def run(script, *args):
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    subprocess.run([sys.executable, "-B", str(script), *(str(arg) for arg in args)],
                   cwd=script.parent, env=env, check=True)


def expected_blind(blind):
    seal = blind / "input-seal.json"
    require(digest(seal) == digest(REPAIR / "input-seal.json"), "Blind selection receipt differs")
    require(digest(blind / "blind-natural.json") == load(seal)["case_sha256"],
            "Blind natural selection differs")


def expected_model(model):
    require(digest(model.parent / "verified-assets.json") == digest(BASE / "verified-assets.json"),
            "Model assets receipt differs")
    assets = load(BASE / "verified-assets.json")["assets"]
    require(all((model / name).stat().st_size == item["bytes"] for name, item in assets.items()),
            "Model asset sizes differ")
    # The frozen scorer verifies every asset digest before using it.


def select(ancestor, wording, splits, output, scratch):
    previous = scratch / "prior"
    run(ancestor / "native.py", "prepare", "--source", splits, "--work", previous)
    require(digest(previous / "input-lock.json") == digest(PARENT / "input-lock.json"),
            "Prior reader selection failed its published lock")
    copyfile(PARENT / "score-seal.json", previous / "score-seal.json")
    run(wording / "repair.py", "select", "--source", splits, "--original", previous, "--work", output)
    expected_blind(output)


def aggregate(experiment, splits, blind, scored, output):
    expected_blind(blind)
    output.mkdir()
    natural = output / "natural.json"
    views = output / "views.json"
    run(experiment / "replicate.py", "summarize", "--source", splits, "--work", scored, "--result", natural)
    run(experiment / "view_diagnosis.py", "--source", splits, "--work", scored,
        "--blind", blind, "--base-outcome", natural, "--output", views)
    return {"natural": natural, "views": views}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    phase_fields = {
        "select": ("splits", "output"),
        "canary": ("model", "metadata", "output"),
        "score": ("model", "blind", "gate", "output"),
        "aggregate": ("splits", "blind", "scored", "output"),
        "verify-original": ("splits", "blind", "scored"),
    }
    subparsers = parser.add_subparsers(dest="phase", required=True)
    for phase, fields in phase_fields.items():
        command = subparsers.add_parser(phase)
        for name in fields:
            command.add_argument(f"--{name}", required=True, type=lambda value: Path(value).expanduser().resolve())
    args = parser.parse_args()
    output = getattr(args, "output", None)
    if output:
        require(not output.exists() and not output.is_relative_to(ROOT),
                "Choose a fresh private output outside the repository")
        require(output.parent.is_dir(), "Create the private output's parent first")
    verify_files()
    if getattr(args, "model", None):
        expected_model(args.model)
    if getattr(args, "splits", None):
        split_pin = load(PARENT / "protocol.json")["source_split_sha256"]
        require(digest(args.splits / "split-manifest.json") == split_pin, "Materialized split manifest differs")
    with TemporaryDirectory(prefix="kam-fewrel-smollm3-") as temporary:
        scratch = Path(temporary)
        experiment, ancestor, wording = stage(scratch)
        if args.phase == "select":
            select(ancestor, wording, args.splits, output, scratch)
        elif args.phase == "canary":
            metadata_pin = next(row["sha256"] for row in load(SOURCE / "download-receipt.json")
                                if row["name"] == "pid2name.json")
            require(digest(args.metadata) == metadata_pin, "Author relation glossary differs")
            sealed = scratch / "sealed"
            sealed.mkdir()
            copyfile(REPAIR / "input-seal.json", sealed / "input-seal.json")
            run(experiment / "replicate.py", "canary", "--meta", args.metadata,
                "--model", args.model, "--work", sealed, "--result", output)
        elif args.phase == "score":
            expected_blind(args.blind)
            run(experiment / "replicate.py", "natural", "--model", args.model, "--work", args.blind,
                "--gate", args.gate, "--result", output)
        elif args.phase == "aggregate":
            aggregate(experiment, args.splits, args.blind, args.scored, output)
        else:
            require(digest(args.scored / "score-receipt.json") == digest(BASE / "score-receipt.json"),
                    "Original score receipt differs")
            recomputed = aggregate(experiment, args.splits, args.blind, args.scored, scratch / "aggregate")
            require(all(digest(path) == digest(ARTIFACTS[name]) for name, path in recomputed.items()),
                    "Recomputed aggregate differs from the publication")
            print("Original natural and retrospective aggregates matched byte-for-byte.")


if __name__ == "__main__":
    main()
