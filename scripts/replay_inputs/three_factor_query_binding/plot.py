"""Plot paired learning curves and fixed-weight odd-signal interventions."""

from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


COLORS = {"affine": "#6e7785", "silu": "#207e93", "shifted_odd": "#bf633d", "cubic": "#7654a5"}
NAMES = {"affine": "Affine", "silu": "Ordinary SiLU", "shifted_odd": "Shifted odd correction", "cubic": "Cubic control"}


def plot(data, destination):
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1, 1.07]})
    fig.subplots_adjust(left=.065, right=.975, bottom=.22, top=.73, wspace=.32)
    updates = data["ages"][1:]
    chips = np.log2(updates)
    for ax, lane, title in zip(axes[:2], ("colocated", "split"),
                               ("All factors in the query", "One factor in the key"), strict=True):
        for arm, color in COLORS.items():
            archive = [row for key, row in data["panels"][lane]["held"].items() if key.endswith(":"+arm)]
            values = np.asarray([[100*row[str(age)]["strict"] for age in updates] for row in archive])
            ax.fill_between(chips, values.min(axis=0), values.max(axis=0), color=color, alpha=.13)
            linestyle = ":" if arm == "affine" else "-"
            ax.plot(chips, values.mean(axis=0), color=color, linestyle=linestyle, lw=2, marker="o", ms=3.5)
        ax.set_xticks([0, 3, 6, 9], ["1", "8", "64", "512"])
        ax.set_title(title, loc="left", fontsize=14, weight="bold")
        ax.set_xlabel("Training updates, log scale")
        ax.set_ylim(-4, 104)
        ax.grid(axis="y", color="#ccd4dc", alpha=.65)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Strict held accuracy (%)")

    ax = axes[2]
    metrics = ("strict", "isolate_odd_addition_strict", "remove_odd_addition_strict")
    for arm, offset in (("shifted_odd", -.13), ("cubic", .13)):
        cohort = [row["512"] for name, row in data["panels"]["colocated"]["held"].items() if name.endswith(":"+arm)]
        for i, metric in enumerate(metrics):
            values = np.asarray([100*row[metric] for row in cohort])
            ax.scatter(i+offset+np.linspace(-.065, .065, len(values)), values,
                       c=COLORS[arm], alpha=.42, s=20, linewidth=0)
            ax.scatter(i+offset, values.mean(), c=COLORS[arm], s=85, marker="D", edgecolor="white")
    ax.set_xticks(range(3), ["Full\nscore", "Odd addition\nalone", "Odd addition\nremoved"])
    ax.set_title("Edit the same trained weights", loc="left", fontsize=14, weight="bold")
    ax.set_ylim(-4, 104)
    ax.grid(axis="y", color="#ccd4dc", alpha=.65)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.065, .94, "Where the three factors meet changes what the score can learn",
             va="top", fontsize=21, weight="bold", color="#142539")
    fig.text(.065, .85, "Eight paired fits, 216 held families per fit. A family succeeds only in all 16 reflected views.",
             va="top", fontsize=11, color="#465971")
    legends = [Line2D([], [], color=color, marker="o", linestyle=":" if arm == "affine" else "-", label=NAMES[arm])
               for arm, color in COLORS.items()]
    fig.legend(handles=legends, loc="lower center", bbox_to_anchor=(.5, .075), frameon=False, ncol=4)
    fig.text(.5, .045, "Shading spans the fixed fits. Dots show individual fit outcomes and diamonds their mean.",
             ha="center", color="#465971", fontsize=9)
    for extension in ("png", "pdf"):
        fig.savefig(destination.with_suffix("."+extension), dpi=150, facecolor="white")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("held", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.held.read_bytes()), args.destination)
