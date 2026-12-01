"""Reproduce the private-input-bound E166 result in an isolated CPU replay."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent
SOURCES = ("PROTOCOL.md", "design.json", "coordinates.py", "run_e166.py")


def read(path):
    return json.loads(path.read_bytes())


def numeric(value):
    if isinstance(value, dict):
        ignored = {"development_receipt_sha256", "dev_ids_private",
                   "private_generated_episode_count", "original_private_development_sha256"}
        return {k: numeric(v) for k, v in value.items() if "seconds" not in k and k not in ignored}
    if isinstance(value, list):
        return [numeric(item) for item in value]
    return value


def phase(args):
    for path in (args.checkout, args.checkout / "scripts", args.e163_root):
        sys.path.insert(0, str(path))
    import experiment
    import run as prior
    import torch

    experiment.ROOT = args.e163_root
    experiment.REPO = args.checkout
    experiment.MODELS = args.checkpoint_root
    prior.ROOT = args.e163_root
    prior.REPO = args.checkout
    prior.MODELS = args.checkpoint_root
    prior.DECODER_SOURCE_MANIFEST = args.checkpoint_root / "manifest.json"
    import coordinates

    coordinates.ROOT = args.work
    coordinates.ORIGINAL = args.e163_root
    import run_e166

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase == "dev":
        run_e166.run_dev()
    else:
        run_e166.run_held()


def replay(args):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory(prefix="e166-replay-") as temp:
        work = Path(temp)
        receipts = work / "receipts"
        receipts.mkdir(mode=0o700)
        for name in SOURCES:
            copy2(PACKAGE / name, work / name)
        copy2(PACKAGE / "receipts" / "design-lock.json", receipts)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--e163-root", str(args.e163_root),
               "--checkout", str(args.checkout), "--checkpoint-root", str(args.checkpoint_root), "--work", str(work)]
        subprocess.run([*cmd, "--phase", "dev"], check=True, timeout=120, env=env, capture_output=True)
        dev = read(receipts / "development.json")
        if numeric(dev) != numeric(read(PACKAGE / "receipts" / "development-summary.json")):
            raise ValueError("development replay differs")
        subprocess.run([*cmd, "--phase", "held"], check=True, timeout=120 - dev["elapsed_seconds"],
                       env=env, capture_output=True)
        if numeric(read(receipts / "held.json")) != numeric(read(PACKAGE / "receipts" / "held.json")):
            raise ValueError("held numeric replay differs")
    print("E166 offline replay reproduced all non-clock numeric fields.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--e163-root", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--phase", choices=("dev", "held"))
    args = parser.parse_args()
    for option in ("e163_root", "checkout", "checkpoint_root"):
        setattr(args, option, getattr(args, option).resolve())
    if args.phase:
        phase(args)
    else:
        try:
            replay(args)
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            raise SystemExit("E166 replay failed with " + type(err).__name__) from None


if __name__ == "__main__":
    main()
