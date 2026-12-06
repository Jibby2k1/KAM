"""Show how paired hidden-state rotation changes the output-table swap cost."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROLES = ("validation", "book", "fr")
NAMES = ("Native validation", "Books", "Federal Register")
MODES = ("recipient", "raw", "sham", "aligned")
LABELS = ("Own table", "Raw donor", "Mispaired map", "Paired map")
COLORS = ("#283d52", "#bd583a", "#966982", "#138792")


def plot(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.7), sharex=True)
    for ax, group, title in zip(axes, ROLES, NAMES, strict=True):
        by_direction = summary["panels"][group]["directions"]
        for row in range(2):
            record = by_direction[str(row)]
            nll = record["nll"]
            ax.plot((nll["recipient"], nll["raw"]), (row, row), lw=1, color="#d1dce2")
            for j, (mode, color) in enumerate(zip(MODES, COLORS, strict=True)):
                y = row + (-.12, -.12, .12, .12)[j]
                ax.scatter(nll[mode], y, color=color, s=33, zorder=3)
            ax.text(8.1, row-.19, f"{100*record['penalty_recovered']:.1f}% recovered",
                    va="bottom", color="#315361", size=9)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_yticks((0, 1), ("Head-only state", "Key-only state"))
        ax.set_ylim(1.45, -.50)
        ax.set_xlim(6., 13.2)
        ax.set_xlabel("Next-token NLL (nats)")
        ax.grid(axis="x", alpha=.19)
    fig.suptitle("Matching hidden coordinates rescues most of the output swap",
                 y=.96, fontsize=15, weight="bold")
    fig.text(.5, .87, "An orthogonal map per seed pair is fitted on training contexts. The recipient state stays fixed.",
             ha="center", color="#4d5861")
    handles = [plt.Line2D([0], [0], marker="o", linestyle="none", color=c) for c in COLORS]
    fig.legend(handles, LABELS, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.53, .025))
    fig.subplots_adjust(left=.135, right=.986, top=.75, bottom=.26, wspace=.48)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    plot(json.loads(a.summary.read_text()), a.out)
