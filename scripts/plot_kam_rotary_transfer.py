#!/usr/bin/env python3
"""Plot the paired rotary copy replication and the width-112 evidence edits."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

CASES = (
    ("K1", "Learned bank", "#0d766d", "-", "o"),
    ("T1", "Widened decoder", "#26479d", "-", "s"),
    ("K0", "Fixed bank", "#65817a", (0, (3, 2)), "o"),
    ("T0", "Shared decoder", "#65748e", (0, (2, 2)), "s"),
)


def plot(copy, distance, target):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "kam-rotary-transfer",
                         "text.color": "#1a2742", "axes.labelcolor": "#1a2742",
                         "xtick.color": "#44526a", "ytick.color": "#44526a"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.65), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.78, bottom=.30, wspace=.20)
    fig.text(.085, .926, "Position transfer and distant evidence", fontsize=19, fontweight="bold")
    fig.text(.085, .853, "Rotary decoders trained on 48-token inputs with matched updates",
             fontsize=10.5, color="#44526a")
    x = (48, 80, 112, 160)
    for arm, label, color, pattern, marker in CASES:
        rows = [copy["results"][str(w)]["delayed-copy"]["right"]["absolute"][arm] for w in x]
        left.plot(x, [r["mean"] for r in rows], color=color, linestyle=pattern, marker=marker,
                  linewidth=2.25, markersize=5.2, label=label, zorder=3)
        if arm in ("K1", "T1"):
            for width, row in zip(x,rows,strict=True):
                offset = -1.5 if arm == "K1" else 1.5
                left.scatter([width+offset]*len(row["per_seed"]), row["per_seed"],
                             s=13, color=color, alpha=.3, linewidths=0, zorder=2)
    left.set(title="Delayed copy", xlabel="Input length (tokens)", ylabel="Exact accuracy", xticks=x)
    for arm, label, color, pattern, marker in CASES[:2]:
        y = [distance["results"]["112"][where]["joint_correct"]["means"][arm]
             for where in ("near","middle","far")]
        right.plot(range(3), y, color=color, linestyle=pattern, marker=marker,
                   linewidth=2.25, markersize=5.2, label=label, zorder=3)
    right.set(title="Paired association edits · input length 112",
              xlabel="Distance from answer token to query",
              xticks=range(3), xticklabels=["3–25","45–67","85–107"])
    right.set_ylabel("Both answers exact")
    for axis in (left,right):
        axis.set_ylim(0.,1.04)
        axis.set_yticks([0.,.2,.4,.6,.8,1.])
        axis.yaxis.set_major_formatter(PercentFormatter(1.))
        axis.grid(axis="y", color="#dce3ea", linewidth=.75)
        axis.spines[["top","right","left"]].set_visible(False)
        axis.spines["bottom"].set_color("#b8c4d0")
        axis.tick_params(length=0, pad=5)
        axis.title.set_fontsize(12)
        axis.title.set_fontweight("bold")
        axis.title.set_ha("left")
        axis.title.set_position((0., 1.02))
    right.tick_params(labelleft=True)
    lines, labels = left.get_legend_handles_labels()
    fig.legend(lines,labels,loc="lower left",bbox_to_anchor=(.076,.112),ncol=4,frameon=False)
    fig.text(.085,.065,"Lines show means over five paired seeds. Faint dots show individual copy fits.",
             fontsize=9,color="#44526a")
    fig.savefig(target, dpi=190, facecolor="white",
                metadata={"Date": None} if target.suffix.lower() == ".svg" else None)
    if target.suffix.lower() == ".svg":
        lines = target.read_text().splitlines()
        target.write_text("\n".join(line.rstrip() for line in lines)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("copy", type=Path)
    p.add_argument("distance", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    plot(json.loads(a.copy.read_text()), json.loads(a.distance.read_text()), a.target)
