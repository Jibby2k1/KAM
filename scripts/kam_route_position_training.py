#!/usr/bin/env python3
"""Run matched route training with a balanced mixture of bridge positions."""
import argparse
from pathlib import Path

import torch

from eval_kam_direct_route_position import FixedPositionAttention, score_positions
from kam_adapter_preservation import digest
from kam_direct_route_supervision import RUNS, load_updated, score_2wiki, train
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_route_position_training import PROTOCOL


def evaluate(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    name, identity, adapter_sha, model, stack, projection, attention = load_updated(
        root, source, work, index, FixedPositionAttention, position_train=True)
    assert identity["position_plan_sha256"] == digest(work / "route-position-training.json")
    positions = score_positions(work, identity, model, stack, projection, attention, ("protected", "flash"))
    intact = score_2wiki(work, identity, model, stack, projection, attention)
    write_json(work / f"position-eval-{name}.json", identity | {
        "protocol": PROTOCOL, "adapter_sha256": adapter_sha, "positions": positions, "intact": intact})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("mode", choices=("pilot", "train", "evaluate"))
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    args = parser.parse_args()
    if args.mode == "evaluate":
        evaluate(args.root, args.source, args.work, args.index)
    else:
        assert args.mode != "pilot" or args.index < 2
        train(args.root, args.source, args.work, args.index, pilot=args.mode == "pilot", position_train=True)
