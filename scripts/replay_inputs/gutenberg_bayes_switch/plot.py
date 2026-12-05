"""Plot transfer contrasts and the observed forgetting of initial cache trust."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(folder, output):
    summary = json.loads((folder / "summary.json").read_text())
    receipts = [json.loads(path.read_text()) for path in sorted(folder.glob("held-*.json"))]
    names = ("austen", "melville", "douglass")
    labels = ("Austen", "Melville", "Douglass")
    colors = ("#245BA2", "#13745C", "#8D4275")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.25), layout="constrained")
    for i, (name, label, color) in enumerate(zip(names, labels, colors)):
        panels = summary["domains"][name]["panels"]["all"]["contrasts"]
        for j, arm in enumerate(("stateless", "recurrent")):
            row = panels[f"bayes_over_{arm}"]
            gain = row["gain"]
            left.errorbar(gain, i + (j - .5)*.25, xerr=[[gain-row["ci95"][0]], [row["ci95"][1]-gain]],
                          marker=("o","s")[j], capsize=3, color=color, label=arm.capitalize() if i == 0 else None)
        stresses = [r["domains"][name]["stability"] for r in receipts]
        gap = np.max([s["max_logit_gap"] for s in stresses], axis=0)
        right.semilogy(np.where(gap > 1e-8, gap, np.nan), color=color, label=label)
    right.semilogy(stresses[0]["bounds"], color="#3D3D3D", linestyle="--", label="Sharp one-step bound iterated")
    left.axvline(0, color="0.5", linewidth=.9)
    left.axvline(.005, color="0.4", linestyle=":", label="Advance threshold")
    left.set(yticks=range(3), yticklabels=labels, ylim=(2.6, -.6),
             xlabel="Bayesian gain in nats per byte", title="Frozen policy on new prose")
    right.set(xlabel="Prior observations in the window", ylabel="Largest remaining log-odds gap",
              xlim=(0, 120), ylim=(1e-8, 13), title="Same text, two opposite initial beliefs")
    left.grid(axis="x", alpha=.18)
    right.grid(alpha=.18)
    left.legend(loc="best", frameon=False, fontsize=8)
    right.legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.receipts, a.output)
