"""Export the displayed routing quantities from the checked aggregate receipts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from report import AGES, ARCH, OBJECTIVES, REGIMES, SEEDS, open_receipts


def view(data, arm, regime, objective, age, seeds):
    frames = [data[str(s)][regime]["orbit"]["arms"][arm][objective][age] for s in seeds]
    slots = np.mean([frame["slot_matrix"][-1] for frame in frames], axis=0)
    mass = np.mean([frame["head_role_mass"] for frame in frames], axis=0).reshape(8, 4)
    roles = np.column_stack((mass, np.clip(1 - mass.sum(axis=1), 0, 1)))
    candidate = np.mean([frame["head_record_mass"][-1] for frame in frames])
    gold = np.mean([frame["pointer_top1"] for frame in frames])
    return slots.round(6).tolist(), roles.round(6).tolist(), round(float(candidate), 6), round(float(gold), 6)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = open_receipts(args.receipts)
    payload = {
        arm: {regime: {objective: {
            label: [view(data, arm, regime, objective, age, seeds) for age in AGES]
            for label, seeds in [("mean", SEEDS), *((str(seed), (seed,)) for seed in SEEDS)]
        } for objective in OBJECTIVES} for regime in REGIMES} for arm in ARCH
    }
    args.output.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
