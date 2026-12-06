"""Apply the frozen cross-publisher confirmation rule to sealed scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scale.summarize import ARMS, SEEDS, compare, read, row_metrics

ROLES = ("gao", "usgs")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(study, fit_seal):
    seal_path = study / "SEALED.json"
    seal = read(seal_path)
    assert seal["fits"] == digest(fit_seal)
    assert seal["protocol"] == digest(study / "PROTOCOL.md")
    all_scores = {}
    for arm in ARMS:
        all_scores[arm] = []
        for seed in SEEDS:
            result = read(study / "results" / f"{seed}-{arm}.json")
            assert (result["arm"], result["seed"], result["step"], result["seal"]) == (
                arm, seed, "8192", digest(seal_path)
            )
            assert set(result["scores"]) == set(ROLES)
            all_scores[arm].append(result["scores"])

    panels = {}
    for role in ROLES:
        groups = sorted(all_scores["dot"][0][role]["all"])
        assert len(groups) == 8
        assert all(
            sorted(row[role]["all"]) == groups
            for scores in all_scores.values() for row in scores
        )
        raw = {
            arm: np.array([[row[role]["all"][group] for group in groups] for row in scores])
            for arm, scores in all_scores.items()
        }
        assert all(np.all(rows[..., 0] == 3072) for rows in raw.values())
        rng = np.random.default_rng(760136)
        draw = rng.multinomial(8, np.full(8, 1 / 8), size=12000).astype(float)
        seeds = rng.multinomial(3, np.full(3, 1 / 3), size=len(draw))
        contrasts = compare(raw, draw, seeds)
        passes = {}
        for control in ("dot", "sham"):
            improvement = contrasts[control]["likelihood"]
            recovery = contrasts[control]["eligible_recovery"]
            passes[control] = (
                improvement["mean"] >= .002
                and improvement["source_ci"][0] > 0
                and sum(delta > 0 for delta in improvement["seeds"]) >= 2
                and recovery["mean"] >= .02
            )
        panels[role] = dict(
            groups=len(groups), metrics={arm: row_metrics(rows) for arm, rows in raw.items()},
            contrasts=contrasts, passes=passes,
        )
    return dict(seal=digest(seal_path), panels=panels,
                advances=all(all(panel["passes"].values()) for panel in panels.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("fit_seal", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.study, args.fit_seal), indent=2, allow_nan=False) + "\n")
