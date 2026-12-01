"""Regenerate the checked E163 development and held numeric results offline."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent
SOURCES = ("PROTOCOL.md", "design.json", "experiment.py", "run.py")


def read(path):
    return json.loads(path.read_bytes())


def numeric(value):
    if isinstance(value, dict):
        ignored = {"development_selection_sha256", "private_original_selection_sha256",
                   "dev_episode_identities", "episode_hashes_count"}
        return {k: numeric(v) for k, v in value.items() if "seconds" not in k and k not in ignored}
    if isinstance(value, list):
        return [numeric(item) for item in value]
    return value


def invoke_phase(args):
    sys.path.insert(0, str(args.checkout / "scripts"))
    sys.path.insert(0, str(args.checkout))
    import experiment
    import torch

    experiment.ROOT, experiment.REPO, experiment.MODELS = args.work, args.checkout, args.checkpoint_root
    import run

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase == "dev":
        run.benchmark_dev()
    else:
        run.benchmark_held()


def replay(args):
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory(prefix="e163-replay-") as temporary:
        work = Path(temporary)
        (work / "receipts").mkdir(mode=0o700)
        for name in SOURCES:
            copy2(PACKAGE / name, work / name)
        base = [sys.executable, "-B", str(Path(__file__).resolve()), "--checkout", str(args.checkout),
                "--checkpoint-root", str(args.checkpoint_root), "--work", str(work)]
        subprocess.run([*base, "--phase", "dev"], check=True, timeout=480, env=environment, capture_output=True)
        replay_dev = read(work / "receipts" / "development-selection.json")
        original_dev = read(PACKAGE / "receipts" / "development-summary.json")
        if numeric(replay_dev) != numeric(original_dev):
            raise ValueError("development selection or other numeric fields differ")
        subprocess.run([*base, "--phase", "held"], check=True, timeout=480 - replay_dev["elapsed_seconds"],
                       env=environment, capture_output=True)
        replay_held = read(work / "receipts" / "held-outcome.json")
        original_held = read(PACKAGE / "receipts" / "held-outcome.json")
        if numeric(replay_held) != numeric(original_held):
            raise ValueError("held numeric fields differ")
    print("E163 offline replay matched all non-clock development and held fields.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, help="internal isolated replay directory")
    parser.add_argument("--phase", choices=("dev", "held"), help="internal replay stage")
    args = parser.parse_args()
    args.checkout, args.checkpoint_root = args.checkout.resolve(), args.checkpoint_root.resolve()
    if args.phase:
        invoke_phase(args)
    else:
        try:
            replay(args)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise SystemExit("E163 replay failed with " + type(error).__name__) from None


if __name__ == "__main__":
    main()
