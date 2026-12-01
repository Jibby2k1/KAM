#!/usr/bin/env python3
"""Replay the generated choice-only timing via the locked source closure."""

from argparse import ArgumentParser
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_public import PRIOR, checked_sources


spec = importlib.util.spec_from_file_location("public_localize_replay", PRIOR / "replay.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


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
    env, deps = parent.replay_env(args.deps)
    source, closure, localization, _ = checked_sources()
    bootstrap = ("from pathlib import Path; import sys, choice_timing; "
                 "choice_timing.ancestor.source.DEPS = Path(sys.argv.pop(1)); choice_timing.main()")
    with TemporaryDirectory(prefix="kam-prefix-choice-timing-") as scratch:
        root = Path(scratch)
        parent.materialize(root, closure)
        (root / "native_prefix_localize" / "aggregate.json").write_bytes(localization)
        work = root / "native_prefix_choice_timing"
        work.mkdir()
        for name, path in source.items():
            shutil.copyfile(path, work / name)
        command = [sys.executable, "-B", "-c", bootstrap, deps]
        if args.static_check:
            command.append("--static-check")
        else:
            command.extend(("--model", str(args.model.resolve()), "--output", str(args.output.resolve())))
        subprocess.run(command, cwd=work, env=env, check=True)


if __name__ == "__main__":
    main()
