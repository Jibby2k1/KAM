#!/usr/bin/env python3
"""Relocate the exact source closure to a temporary private replay directory."""

from argparse import ArgumentParser
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import BASE, PRIOR_LOCK, PRIOR_NATIVE, PRIOR_RECEIPT, REPO, check_sources


BOOTSTRAP = """
from pathlib import Path
import runpy
import sys
import prepare

prepare.REPO, prepare.SCOPE, prepare.ASSETS, prepare.CACHE = map(Path, sys.argv[1:5])
script = sys.argv[5]
sys.argv = sys.argv[5:]
runpy.run_path(script, run_name="__main__")
"""


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, help="authorized directory containing the opaque .json.gz inputs")
    parser.add_argument("--assets", type=Path, help="verified offline GTR model and asset manifest")
    parser.add_argument("--cache", type=Path, help="verified candidate vector cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--fixture-only", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Darwin":
        raise SystemExit("The locked native binary replay requires macOS.")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Choose a fresh output path.")
    if not args.fixture_only and not all(path and path.is_dir() for path in (args.scope, args.assets, args.cache)):
        raise SystemExit("Use existing authorized --scope, --assets, and --cache directories for a full replay.")
    check_sources()
    sdk = args.sdk
    if sdk is None:
        found = Path(subprocess.check_output(
            ["/usr/bin/xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True,
        ).strip()).resolve()
        historical = found.with_name("MacOSX26.5.sdk")
        sdk = historical if historical.is_dir() else found
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="0", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    with TemporaryDirectory(prefix="kam-rank-workers-") as folder:
        root = Path(folder)
        stage, earlier, native = root / BASE.name, root / "exact_partial_corpus_rank", root / "metal_exact_partial_rank"
        for path in (stage, earlier, native):
            path.mkdir()
        for name in ("protocol.json", "planning-lock.json", "lock.json", "prepare.py", "run.py", "select.cc"):
            shutil.copyfile(BASE / name, stage / name)
        shutil.copyfile(PRIOR_LOCK, earlier / "real-lock.json")
        shutil.copyfile(PRIOR_RECEIPT, earlier / "signed-development-receipt.json")
        shutil.copyfile(PRIOR_NATIVE, native / "native.cc")
        command = [
            "/usr/bin/clang++", "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-pthread",
            "-fPIC", "-dynamiclib", "-isysroot", str(sdk.resolve()), "select.cc", "-o", "select.dylib",
        ]
        subprocess.run(command, cwd=stage, check=True)
        run_args = ["run.py", "--native", str(stage / "select.dylib"), "--output", str(output)]
        if args.fixture_only:
            subprocess.run([sys.executable, "-B", *run_args, "--fixture-only"], cwd=stage, env=env, check=True)
            return
        prefix = [sys.executable, "-B", "-c", BOOTSTRAP, str(REPO), str(args.scope.resolve()),
                  str(args.assets.resolve()), str(args.cache.resolve())]
        for step in ("select", "encode"):
            subprocess.run([*prefix, "prepare.py", step], cwd=stage, env=env, check=True)
        subprocess.run([*prefix, *run_args], cwd=stage, env=env, check=True)


if __name__ == "__main__":
    main()
