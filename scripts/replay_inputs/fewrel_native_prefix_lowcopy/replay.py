#!/usr/bin/env python3
"""Replay the pinned low-copy cache in restricted temporary storage."""

from argparse import ArgumentParser
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import BASE, PREVIOUS, RESULT, digest, require, sources


BOOTSTRAP = """
from pathlib import Path
import sys
import lowcopy

lowcopy.DEPS = Path(sys.argv.pop(1))
lowcopy.main()
"""


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fixture", "seal", "time"))
    cli.add_argument("--deps", type=Path, help="verified local MLX dependency directory")
    cli.add_argument("--model", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--blind", type=Path)
    cli.add_argument("--input-lock", type=Path)
    cli.add_argument("--previous-panel", type=Path, help="authorized private positions from the older warm panel")
    args = cli.parse_args()
    if args.phase != "seal" and not all((args.deps, args.model, args.output)):
        raise SystemExit("Device phases require --deps, --model and a fresh --output.")
    if args.output and args.output.exists():
        raise SystemExit("Choose a fresh output path.")
    if args.phase != "fixture" and not all((args.blind, args.input_lock, args.previous_panel)):
        raise SystemExit("Supply the three exact authorized private files for natural panel replay.")
    files, plan = sources()
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    dependencies = str(args.deps.resolve()) if args.deps else ""
    if dependencies:
        previous_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = dependencies + (os.pathsep + previous_pythonpath if previous_pythonpath else "")
    with TemporaryDirectory(prefix="kam-fewrel-one-shot-") as work:
        root = Path(work)
        stage = root / BASE.name
        earlier = root / "native_prefix_timing_panel"
        stage.mkdir()
        earlier.mkdir()
        for name, item in files.items():
            if args.phase == "seal" or name not in {"fixture.json", "fixture-admission.json"}:
                shutil.copyfile(item, stage / name)
        for item in ("panel.py", "execution-lock.json"):
            shutil.copyfile(PREVIOUS / item, earlier / item)
        command = [sys.executable, "-B", "-c", BOOTSTRAP, dependencies]
        if args.phase != "seal":
            subprocess.run([*command, "fixture", "--model", str(args.model.resolve())], cwd=stage, env=env, check=True)
            require(digest((stage / "fixture.json").read_bytes()) == digest(files["fixture.json"].read_bytes()),
                    "Generated replay did not reproduce the registered fixture")
        if args.phase == "fixture":
            with args.output.resolve().open("xb") as out:
                out.write((stage / "fixture.json").read_bytes())
            return
        natural = root / "native_prefix_reader" / "native-v1"
        natural.mkdir(parents=True)
        for item, key, target in (
            (args.blind, "blind_source_sha256", natural / "blind-case-pairs.json"),
            (args.input_lock, "blind_input_lock_sha256", natural / "input-lock.json"),
            (args.previous_panel, "parent_warm_panel_sha256", earlier / "panel.private.json"),
        ):
            require(digest(item.read_bytes()) == plan["source"][key], "A private replay input does not match its commitment")
            shutil.copyfile(item, target)
        subprocess.run([*command, "seal"], cwd=stage, env=env, check=True)
        expected = json.loads(gzip.decompress(RESULT.read_bytes()))["natural_receipt"]
        require(json.loads((stage / "natural-receipt.json").read_bytes()) == expected,
                "Natural replay selection did not reproduce the registered commitments")
        if args.phase == "time":
            subprocess.run([*command, "time", "--model", str(args.model.resolve()), "--output", str(args.output.resolve())],
                           cwd=stage, env=env, check=True)


if __name__ == "__main__":
    main()
