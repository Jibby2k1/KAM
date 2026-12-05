"""Visualize held performance, the fitted score geometry and optimization."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    fig, (performance, geometry, learning) = plt.subplots(
        1, 3, figsize=(13.4, 4.5), layout="constrained"
    )
    groups = np.arange(3)
    palette = {"raw_qa": "#607588", "additive": "#147B73", "silu": "#6651A0"}
    labels = {"raw_qa": "Frozen QA", "additive": "Additive", "silu": "SiLU"}
    for i, arm in enumerate(labels):
        tests = ([data[arm]] if arm == "raw_qa"
                 else [run["test"] for run in data["fits"][arm].values()])
        values = np.array([
            [t["native"]["both_correct"] / t["native"]["pairs"],
             t["stress"]["both_correct"] / t["stress"]["pairs"],
             t["removed"]["accepted"] / t["removed"]["attempts"]]
            for t in tests
        ]) * 100
        positions = groups + (i - 1) * 0.24
        bars = performance.bar(positions, values.mean(axis=0), 0.22, color=palette[arm],
                               label=labels[arm])
        performance.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        if arm == "raw_qa":
            continue
        for j, entry in enumerate(values):
            performance.scatter(positions + (j - 1) * 0.036, entry, s=12,
                                color="#19232B", zorder=3, alpha=0.65)
        runs = data["fits"][arm].values()
        for j, run in enumerate(runs):
            mass = np.array(run["geometry"]["gradient_singular_mass"])
            geometry.plot(range(1, 6), 100 * np.cumsum(mass)[:5],
                          color=palette[arm], alpha=0.75, lw=1.8,
                          label=labels[arm] if j == 0 else None)
            history = np.array(run["penalized_train_loss"])
            learning.plot(range(len(history)), history, color=palette[arm], lw=1.4,
                          alpha=0.8, label=labels[arm] if j == 0 else None)

    performance.set_xticks(groups, ["Native\nboth correct", "Added mentions\nboth correct",
                                   "Evidence removed\naccepted"])
    performance.set(ylabel="Percent", ylim=(0, 116), title="Held coverage and abstention")
    performance.legend(fontsize=8, frameon=False, loc="upper center", ncols=3)
    geometry.set(xlabel="Leading singular directions", ylabel="Cumulative squared gradient (%)",
                 ylim=(0, 105), title="How score sensitivity changes")
    geometry.set_xticks(range(1, 6))
    geometry.legend(frameon=False, loc="lower right")
    learning.set(xlabel="Optimizer step", ylabel="Penalized training loss (nats)",
                 title="Learning across three seeds")
    learning.legend(frameon=False)
    for ax in (performance, geometry, learning):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
    fig.savefig(args.figure, dpi=175, facecolor="white")


if __name__ == "__main__":
    main()
