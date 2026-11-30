#!/usr/bin/env python3
"""Compare deterministic and relaxed QASPER abstention frontiers."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from analyze_kam_abstention_frontier import Point, lower_hull


def plot(result, destination):
    test = result["test"]
    native = test["native_seed_papers"]
    scale = int(test["cost_units_per_f1"]) * test["supported_seed_papers"]
    data = [Point(row["cutoff"], row["recovered"], int(row["cost_units"])) for row in test["frontier"]]
    hull = lower_hull(data)
    fig, ax = plt.subplots(figsize=(8.8, 5.2), layout="constrained")
    ax.set_title("What a first-token abstention score can recover on QASPER", fontsize=13, fontweight="bold")
    ax.step([100*p.cost/scale for p in data], [100*p.gain/native for p in data], color="#355c7d",
            where="post", linewidth=2.2, label="One shared cutoff")
    ax.plot([100*p.cost/scale for p in hull], [100*p.gain/native for p in hull], color="#b26538",
            linestyle="--", linewidth=2, label="Shared cutoff mixture · expected")
    oracle = test["checkpoint_specific"]["at_least_two_improving_seeds"]
    ax.scatter(oracle["f1_cost_points"]["decimal"], 100*oracle["recovered"]/native, s=65, color="#31806b",
               marker="D", label="Per-checkpoint cutoffs · hindsight", zorder=4)
    replay = result["development_selected_checkpoint_replay"]["test"]
    ax.scatter(replay["f1_cost_points"]["decimal"], replay["recovery_points"]["decimal"], s=65,
               color="#67528c", marker="o", label="Per-checkpoint cutoffs · development replay", zorder=4)
    ax.axvline(2, color="#6a7380", linewidth=1, linestyle=":")
    ax.axhline(5, color="#6a7380", linewidth=1, linestyle=":")
    ax.text(2.04, .23, "2-point F1 budget", color="#4f5965", fontsize=9)
    ax.text(3.89, 5.16, "+5-point target", color="#4f5965", fontsize=9, ha="right")
    ax.set(xlim=(0, 4), ylim=(0, 9.3), xlabel="Supported answer F1 loss budget (points)",
           ylabel="Additional correct abstention (percentage points)")
    ax.grid(axis="y", color="#e1e7ed", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.savefig(destination, dpi=185)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_bytes()), args.figure)
