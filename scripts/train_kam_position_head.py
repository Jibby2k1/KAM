#!/usr/bin/env python3
"""Run the matched position-diverse four-head comparison."""
import argparse
from pathlib import Path

from kam_direct_route_supervision import POSITION_HEAD_RUNS, train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=range(len(POSITION_HEAD_RUNS)))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    assert not args.pilot or args.index < 2
    train(args.root, args.source, args.work, args.index, pilot=args.pilot,
          head_budget=True, position_train=True)
