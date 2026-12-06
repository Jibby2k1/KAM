"""Render the distant ranking comparison from its aggregate receipt."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"moment": "#b05a32", "centered": "#166e74", "pca": "#626c82"}
LABELS = {"moment": "Raw score moments", "centered": "Row-centered moments", "pca": "Key PCA"}
AGES = (0, 4096, 8192, 12288)


def plot(report, destination):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), layout="constrained")
    for column, width in enumerate(("192", "288")):
        trajectory = report["results"][width]["positive"]
        x = np.array(AGES) * 1024 / 1e6
        for method, color in COLORS.items():
            trace = [trajectory[str(age)]["metrics"][method]["all"] for age in AGES]
            label = LABELS[method]
            axes[0, column].plot(x, [100 * v["slots"] for v in trace],
                                 "o-", color=color, label=label)
            axes[1, column].plot(x, [100 * v["recovery"] for v in trace],
                                 "o-", color=color, label=label)
        full = [trajectory[str(age)]["metrics"]["full"]["all"] for age in AGES]
        axes[1, column].plot(x, [100 * v["recovery"] for v in full],
                             "--", color="#282a2c", label="Full rank")
        axes[0, column].set_title(f"Decoder width {width}")
        axes[0, column].set_ylabel("Original distant slots retained (%)")
        axes[1, column].set_ylabel("Eligible correct-token recovery (%)")
        for row in range(2):
            axis = axes[row, column]
            axis.set_xlabel("Training targets (millions)")
            axis.grid(axis="y", alpha=.22)
            axis.set_xticks(x, [f"{t:.2f}".rstrip("0").rstrip(".") for t in x])
    axes[1, 0].legend(loc="best", frameon=False, fontsize=9)
    figure.suptitle("Does fitting score differences preserve distant retrieval?", fontsize=17)
    figure.savefig(destination, dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.output)
