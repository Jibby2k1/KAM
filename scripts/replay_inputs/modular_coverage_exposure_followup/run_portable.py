"""Replay the exact archived stage source in a separate output directory."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path
from shutil import copyfile
import os
import sys

PACKAGE = Path(__file__).resolve().parent
REPOSITORY = PACKAGE.parents[2]
SOURCES = ("protocol.json", "coverage_fit.py", "coverage_score.py", "replay_verify.py")


def run(stage, work, index):
    if stage == "init":
        work.mkdir(mode=0o700)
        for name in SOURCES:
            copyfile(PACKAGE / name, work / name)
        return

    sys.path.insert(0, str(work))
    fit = import_module("coverage_fit")
    for name in SOURCES:
        if fit.digest(work / name) != fit.digest(PACKAGE / name):
            raise ValueError(f"Changed replay input {name}")
    fit.REPO = REPOSITORY
    fit.HELPERS = REPOSITORY / "scripts/replay_inputs/modular_smallprime_fourier"
    sys.path.insert(0, str(REPOSITORY))
    sys.path.insert(0, str(fit.HELPERS))
    helpers = import_module("fit_study")
    helpers.REPO = REPOSITORY

    if stage == "verify":
        import_module("replay_verify").replay()
        return
    plan, base, reference = fit.run_setup()
    if stage == "freeze":
        fit.freeze(plan, base, reference)
        if not (work / "frozen-manifest.json").is_file():
            raise RuntimeError("CPU preflight did not qualify the fit budget")
    elif stage == "fit":
        log = work / f"fit-progress-{index:02d}.log"
        with log.open("x", encoding="utf-8") as handle:
            with redirect_stdout(handle), redirect_stderr(handle):
                fit.train(plan, base, reference, *fit.condition_list(plan)[index])
        print(f"Frozen fit {index + 1}/12 completed.")
    else:
        scoring = import_module("coverage_score")
        if stage == "seal":
            scoring.select(plan, base, reference)
        else:
            scoring.evaluate(plan, base, reference)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", choices=("init", "freeze", "fit", "seal", "evaluate", "verify"))
    parser.add_argument("--index", type=int, choices=range(12))
    args = parser.parse_args()
    if (args.index is not None) != (args.stage == "fit"):
        parser.error("--index is required for fit and applies only to fit")
    run(args.stage, args.work.resolve(), args.index)
