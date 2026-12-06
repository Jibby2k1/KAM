"""Visualize architecture transfer separately from the gradient-route effects."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECTS = ("cpython", "julia")
NAMES = ("CPython", "Julia")
COLORS = ("#167682", "#bc653e")


def plot(summary, output):
    panels = summary["panels"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    specs = (("Full-model benefit", (("dot", "vs. dot"), ("sham", "vs. shifted labels"))),
             ("Bypassed decoder", (("key_average", "Key path"), ("query_average", "Query path"))))
    for i, (ax, (caption, comparisons)) in enumerate(zip(axes, specs, strict=True)):
        ax.axvline(0., color="#7b8994", linewidth=1.)
        for j, (project, color) in enumerate(zip(PROJECTS, COLORS, strict=True)):
            stage = panels[project]
            for row, (name, _) in enumerate(comparisons):
                value = (stage["baseline"][name]["likelihood"] if i == 0
                         else stage["routes"]["body"][name])
                y = row + .26*j
                lo, hi = value["source_seed_ci"]
                ax.hlines(y, lo, hi, color=color, lw=1.7)
                ax.scatter(value["mean"], y, color=color, zorder=3, s=32)
        ax.set_title(caption, loc="left", weight="bold")
        ax.set_yticks([.13, 1.13], [x[1] for x in comparisons])
        ax.set_ylim(1.6, -.35)
        ax.set_xlabel("NLL gain (nats/token)")
        ax.grid(axis="x", alpha=.19)
    fig.suptitle("Address supervision transfers more clearly than either gradient route",
                 y=.965, fontsize=15, weight="bold")
    fig.text(.5, .87, "Fixed checkpoints on two new manual collections. Intervals resample documents and seeds.",
             ha="center", color="#4c565f")
    handles = [plt.Line2D([0], [0], color=c, marker="o") for c in COLORS]
    fig.legend(handles, NAMES, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.53, .025))
    fig.subplots_adjust(left=.18, right=.985, top=.73, bottom=.25, wspace=.34)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
