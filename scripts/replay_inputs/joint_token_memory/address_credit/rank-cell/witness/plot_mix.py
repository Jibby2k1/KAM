"""Plot how often a virtual witness improves the strongest real witness."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("positive", "dot", "sham")
LABELS = ("Correct labels", "Dot", "Shifted labels")


def plot(summary, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.9), sharey=True)
    for ax, (band, title) in zip(axes, (("near", "Recent"), ("far", "Distant")), strict=True):
        data = [summary["bands"][band][name] for name in ARMS]
        count = np.asarray([row["multiple_witnesses"] for row in data])
        large = np.asarray([row["improved_ten_percent"] for row in data])
        small = np.asarray([row["improved"] for row in data]) - large
        stable = count - large - small
        y = np.arange(len(ARMS))
        ax.barh(y, 100 * stable / count, color="#d9e0e4", label="Unchanged")
        ax.barh(y, 100 * small / count, left=100 * stable / count,
                color="#7ba8a9", label="Smaller gain")
        ax.barh(y, 100 * large / count, left=100 * (stable + small) / count,
                color="#197c83", label="At least 10% gain")
        for i, n in enumerate(count):
            ax.text(2, i, f"n = {n}", va="center", color="#263a48", size=9)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_yticks(y, LABELS)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of queries with multiple witnesses (%)")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("Mixing correct witnesses improves a minority of certificates", y=.96,
                 weight="bold", fontsize=15)
    fig.text(.51, .865, "Same final checkpoints and queried hosts as the single-witness comparison.",
             ha="center", color="#4e5860")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(.53, .025))
    fig.subplots_adjust(left=.16, right=.982, top=.73, bottom=.255, wspace=.16)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
