#!/usr/bin/env python3
"""Replay numerical localization in an isolated temporary source tree."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import checked_sources


def materialize(root, closure):
    primary, ancestor, earlier, warm, ancestor_result, lowcopy_result, _ = closure
    for name, sources in (("native_prefix_localize", primary), ("native_prefix_crossover", ancestor),
                          ("native_prefix_lowcopy", earlier), ("native_prefix_timing_panel", warm)):
        dest = root / name
        dest.mkdir()
        for leaf, source in sources.items():
            shutil.copyfile(source, dest / leaf)
    (root / "native_prefix_crossover" / "aggregate.json").write_bytes(ancestor_result)
    (root / "native_prefix_lowcopy" / "aggregate.json").write_bytes(lowcopy_result)


def replay_env(deps_path):
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    deps = str(deps_path.resolve()) if deps_path else ""
    if deps:
        inherited = env.get("PYTHONPATH")
        env["PYTHONPATH"] = deps + (os.pathsep + inherited if inherited else "")
    return env, deps


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--static-check", action="store_true")
    cli.add_argument("--deps", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if not args.static_check and not all((args.deps, args.model, args.output)):
        raise SystemExit("Use --static-check or supply pinned --deps, --model and new --output.")
    if args.output and args.output.exists():
        raise SystemExit("Choose a fresh output path.")
    env, deps = replay_env(args.deps)
    bootstrap = "from pathlib import Path; import sys, localize; localize.ancestor.source.DEPS = Path(sys.argv.pop(1)); localize.main()"
    with TemporaryDirectory(prefix="kam-prefix-localize-") as scratch:
        root = Path(scratch)
        materialize(root, checked_sources())
        command = [sys.executable, "-B", "-c", bootstrap, deps]
        if args.static_check:
            command.append("--static-check")
        else:
            command.extend(("--model", str(args.model.resolve()), "--output", str(args.output.resolve())))
        subprocess.run(command, cwd=root / "native_prefix_localize", env=env, check=True)


if __name__ == "__main__":
    main()
