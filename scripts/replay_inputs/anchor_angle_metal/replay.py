#!/usr/bin/env python3
"""Rebuild the pinned CPU components and replay the offline Metal benchmark."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import check_sources


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--sdk", type=Path, help="macOS SDK path")
    cli.add_argument("--cpu-fixture-only", action="store_true")
    args = cli.parse_args()
    if platform.system() != "Darwin":
        raise SystemExit("This exact Metal and CPU fixture replay needs macOS.")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Choose a fresh output path.")
    source = check_sources()
    frozen = json.loads(source["cpu-parent-protocol.json"].read_bytes())["compiler"]["flags"]
    sdk = args.sdk
    if sdk is None:
        current = Path(subprocess.check_output(
            ["/usr/bin/xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True,
        ).strip()).resolve()
        historical = current.with_name(Path(frozen[frozen.index("-isysroot") + 1]).name)
        sdk = historical if historical.is_dir() else current
    flags = ["-std=c++17", *frozen[:frozen.index("-isysroot")], "-isysroot", str(sdk.resolve())]
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="0",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory(prefix="kam-angle-metal-") as temporary:
        scratch = Path(temporary)
        for name, path in source.items():
            shutil.copyfile(path, scratch / name)
        compiler = "/usr/bin/clang++"
        subprocess.run([compiler, *flags, "angle.cc", "prep.cc", "-o", "angle-raw.dylib"],
                       cwd=scratch, check=True)
        subprocess.run([compiler, *flags, "repair.cc", "-o", "repair.dylib"], cwd=scratch, check=True)
        command = [
            sys.executable, "-B", "run.py", "--cpu-library", str(scratch / "angle-raw.dylib"),
            "--repair-library", str(scratch / "repair.dylib"), "--output", str(output),
        ]
        if args.cpu_fixture_only:
            command.append("--cpu-fixture-only")
        subprocess.run(command, cwd=scratch, env=env, check=True)


if __name__ == "__main__":
    main()
