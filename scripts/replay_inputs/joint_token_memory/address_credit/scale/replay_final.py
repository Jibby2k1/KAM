"""Recompute the final six-arm table and paired contrasts from anonymous groups."""
import argparse
from pathlib import Path

import numpy as np

from summarize import ARMS, ROLES, SEEDS, compare, read, row_metrics


def export(scores, output):
    payload = {}
    for role in ROLES:
        by_arm = {arm: [read(scores / f"{seed}-{arm}.json")["roles"]["8192"][role]["all"]
                        for seed in SEEDS] for arm in ARMS}
        keys = sorted(by_arm["dot"][0])
        for arm, trials in by_arm.items():
            assert all(sorted(trial) == keys for trial in trials)
            payload[f"{role}_{arm}"] = np.asarray([[trial[key] for key in keys] for trial in trials])
    np.savez_compressed(output, **payload)


def verify(path, summary):
    expected = read(summary)
    with np.load(path, allow_pickle=False) as result:
        for role in ROLES:
            raw = {arm: result[f"{role}_{arm}"] for arm in ARMS}
            groups = raw["dot"].shape[1]
            rng = np.random.default_rng(760134)
            draw = rng.multinomial(groups, np.full(groups, 1 / groups), size=12000).astype(float)
            seeds = rng.multinomial(3, np.full(3, 1 / 3), size=len(draw))
            metrics = {arm: row_metrics(x) for arm, x in raw.items()}
            contrasts = compare(raw, draw, seeds)
            prior = expected["panels"][role]["fixed_age"]["8192"]
            assert metrics == prior["metrics"] and contrasts == prior["contrasts"]
            print(f"{role}: six final arm metrics and all exact paired contrasts reproduce")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--export-scores", type=Path)
    args = parser.parse_args()
    if args.export_scores:
        export(args.export_scores, args.replay)
    verify(args.replay, args.summary)
