#!/usr/bin/env python3
"""Rebuild and replay the exact registered rank benchmarks in temporary storage."""

from argparse import ArgumentParser
import gzip
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import RESULTS, SERIAL_RESULT, check_sources, encode


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, help="macOS SDK path")
    parser.add_argument("--parallel", action="store_true", help="replay the eight-query worker comparison")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--fixture-only", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Darwin":
        raise SystemExit("This exact binary replay needs macOS.")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Choose a fresh output path.")
    base_sources, parallel_sources = check_sources()
    sdk = args.sdk
    if sdk is None:
        current = Path(subprocess.check_output(
            ["/usr/bin/xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True,
        ).strip()).resolve()
        locked = current.with_name("MacOSX26.5.sdk")
        sdk = locked if locked.is_dir() else current
    flags = ["-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off"]
    link = ["-fPIC", "-dynamiclib", "-isysroot", str(sdk.resolve())]
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="0",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory(prefix="kam-rank-metal-") as folder:
        scratch = Path(folder)
        ancestor = scratch / "metal_exact_partial_rank"
        ancestor.mkdir()
        for name, source in base_sources.items():
            shutil.copyfile(source, ancestor / name)
        compiler = "/usr/bin/clang++"
        subprocess.run([compiler, *flags, *link, "native.cc", "-o", "native.dylib"],
                       cwd=ancestor, check=True)
        if args.parallel:
            followup = scratch / "metal_exact_partial_rank_parallel"
            followup.mkdir()
            for name, source in parallel_sources.items():
                shutil.copyfile(source, followup / name)
            package = json.loads(gzip.decompress((RESULTS / SERIAL_RESULT).read_bytes()))
            (ancestor / "metal-clean.json").write_bytes(encode(package["clean"]))
            subprocess.run([compiler, *flags, "-pthread", *link, "pool.cc", "-o", "pool.dylib"],
                           cwd=followup, check=True)
            script = [str(followup / "parallel_run.py"), "--pool", str(followup / "pool.dylib")]
        else:
            script = [str(ancestor / "run.py"), "--native", str(ancestor / "native.dylib")]
        command = [sys.executable, "-B", *script, "--output", str(output)]
        for enabled, flag in ((args.cpu_only, "--cpu-only"), (args.fixture_only, "--fixture-only")):
            if enabled:
                command.append(flag)
        subprocess.run(command, cwd=scratch, env=env, check=True)


if __name__ == "__main__":
    main()
