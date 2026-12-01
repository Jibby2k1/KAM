#!/usr/bin/env python3
"""Replay the authorized blind natural timing panel in restricted temporary storage."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import BASE, check_sources, digest, require


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--blind", type=Path, required=True, help="authorized original blind-case-pairs.json")
    cli.add_argument("--input-lock", type=Path, required=True, help="authorized original input-lock.json")
    cli.add_argument("--model", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--seal-only", action="store_true")
    args = cli.parse_args()
    if not args.seal_only and not (args.model and args.model.is_dir() and args.output):
        raise SystemExit("A full offline replay requires the pinned model directory and a fresh output path.")
    if args.output and args.output.exists():
        raise SystemExit("Choose a fresh aggregate name.")
    sources, lock = check_sources()
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory(prefix="kam-fewrel-prefix-warm-") as folder:
        root = Path(folder)
        stage = root / BASE.name
        parent = root / "native_prefix_reader" / "native-v1"
        stage.mkdir()
        parent.mkdir(parents=True)
        for name, source in sources.items():
            shutil.copyfile(source, stage / name)
        shutil.copyfile(args.blind, parent / "blind-case-pairs.json")
        shutil.copyfile(args.input_lock, parent / "input-lock.json")
        prefix = [sys.executable, "-B", "panel.py"]
        for step in ("seal", "validate"):
            subprocess.run([*prefix, step], cwd=stage, env=env, check=True)
        for name in ("panel.private.json", "panel-receipt.json"):
            require(digest((stage / name).read_bytes()) == lock["files"][name],
                    "Private panel does not match its published execution commitment")
        if not args.seal_only:
            subprocess.run([*prefix, "time", "--model", str(args.model.resolve()), "--output", str(args.output.resolve())],
                           cwd=stage, env=env, check=True)


if __name__ == "__main__":
    main()
