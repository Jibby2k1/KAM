#!/usr/bin/env python3
"""Build the exact registered benchmark with repository-relative source paths."""

from argparse import ArgumentParser
from pathlib import Path
import os
import json
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import BASE, DEFAULT_KERNEL, check_sources


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--sdk", type=Path, help="macOS SDK path, default from xcrun")
    cli.add_argument("--kernel-source", type=Path, default=DEFAULT_KERNEL,
                     help="alternate location of the identical locked angle.cc")
    args = cli.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Choose a fresh output path.")
    source = check_sources(args.kernel_source)
    compiler = Path("/usr/bin/clang++")
    if not compiler.is_file():
        raise SystemExit("The exact benchmark runner needs /usr/bin/clang++.")
    common = ["-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-fPIC"]
    if platform.system() == "Darwin":
        sdk = args.sdk
        if sdk is None:
            discovered = Path(subprocess.check_output(
                ["/usr/bin/xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True,
            ).strip()).resolve()
            frozen_flags = json.loads(source["protocol.json"].read_bytes())["compiler"]["flags"]
            historical_name = Path(frozen_flags[frozen_flags.index("-isysroot") + 1]).name
            historical_sdk = discovered.with_name(historical_name)
            sdk = historical_sdk if historical_sdk.is_dir() else discovered
        compile_flags = common + ["-dynamiclib", "-isysroot", str(sdk.resolve())]
        native_name = "angle-raw.dylib"
    elif platform.system() == "Linux":
        compile_flags = common + ["-shared"]
        native_name = "angle-raw.so"
    else:
        raise SystemExit("The replay build supports macOS and Linux.")
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory(prefix="kam-angle-raw-") as temporary:
        scratch = Path(temporary)
        for name, path in source.items():
            shutil.copyfile(path, scratch / name)
        command = [str(compiler), *compile_flags, "angle.cc", "prep.cc", "-o", native_name]
        subprocess.run(command, cwd=scratch, check=True)
        subprocess.run([
            sys.executable, "-B", "run.py", "--library", str(scratch / native_name),
            "--output", str(output),
        ], cwd=scratch, env=env, check=True)


if __name__ == "__main__":
    main()
