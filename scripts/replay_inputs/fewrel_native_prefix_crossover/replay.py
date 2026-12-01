#!/usr/bin/env python3
"""Replay the locked generated prefix-overlap admission in temporary storage."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import checked_sources


BOOTSTRAP = """
from pathlib import Path
import sys
import crossover

crossover.source.DEPS = Path(sys.argv.pop(1))
crossover.main()
"""


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--check-design-only", action="store_true")
    cli.add_argument("--deps", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if not args.check_design_only and not all((args.deps, args.model, args.output)):
        raise SystemExit("Use --check-design-only or supply pinned --deps, --model and a fresh --output.")
    if args.output and args.output.exists():
        raise SystemExit("Choose a fresh output path.")
    primary, earlier, warm, parent_result, _ = checked_sources()
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    deps = str(args.deps.resolve()) if args.deps else ""
    if deps:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = deps + (os.pathsep + existing if existing else "")
    with TemporaryDirectory(prefix="kam-prefix-crossover-") as scratch:
        root = Path(scratch)
        for name, sources in (("native_prefix_crossover", primary),
                              ("native_prefix_lowcopy", earlier),
                              ("native_prefix_timing_panel", warm)):
            dest = root / name
            dest.mkdir()
            for leaf, source in sources.items():
                shutil.copyfile(source, dest / leaf)
        (root / "native_prefix_lowcopy" / "aggregate.json").write_bytes(parent_result)
        command = [sys.executable, "-B", "-c", BOOTSTRAP, deps]
        if args.check_design_only:
            command.append("--check-design-only")
        else:
            command.extend(("--model", str(args.model.resolve()), "--output", str(args.output.resolve())))
        subprocess.run(command, cwd=root / "native_prefix_crossover", env=env, check=True)


if __name__ == "__main__":
    main()
