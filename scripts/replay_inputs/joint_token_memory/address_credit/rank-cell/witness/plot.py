"""Compare certified value retention and observed feasible support loss."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("positive", "dot", "sham")
LABELS = ("Correct labels", "Dot", "Shifted labels")
COLORS = ("#197c83", "#3f526e", "#b06449")


def plot(summary, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), width_ratios=(1.05, 1.05, 1))
    for band, ax in zip(("near", "far"), axes[:2], strict=True):
        ages = summary["panels"][band]
        steps = sorted(ages, key=int)
        x = np.array(steps, dtype=float) * 1024 / 1e6
        for arm, name, color in zip(ARMS, LABELS, COLORS, strict=True):
            median = [ages[t]["metrics"][arm]["cert_over_list"][1] for t in steps]
            ax.plot(x, median, marker="o", color=color, label=name)
        ax.axhline(1, lw=.8, color="#778089", linestyle="--")
        ax.set_title(f"{band.capitalize()} shortlist", loc="left", weight="bold")
        ax.set_yscale("log")
        ax.set_xlabel("Training targets (millions)")
        ax.set_ylabel("Certified value radius / list radius")
        ax.grid(axis="y", alpha=.23)
    ax = axes[-1]
    final = summary["panels"]["far"]["8192"]["metrics"]
    for row, arm in enumerate(ARMS):
        r = final[arm]
        n = r["radius_comparison"]
        ax.barh(row - .15, 100 * r["finite_target_upper"] / n, .25, color=COLORS[row])
        ax.barh(row + .15, 100 * r["finite_random_upper"] / n, .25,
                color=COLORS[row], alpha=.32)
    ax.set_yticks(range(len(ARMS)), LABELS)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Queries with a found support loss (%)")
    ax.set_title("Final distant ray search", loc="left", weight="bold")
    ax.grid(axis="x", alpha=.25)
    fig.suptitle("The shortlist changes before the correct value must disappear",
                 fontsize=15, weight="bold", y=.97)
    fig.text(.5, .89, "Medians use comparable, initially correct queries. Solid bars are targeted directions, pale bars random.",
             ha="center", color="#505b62")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.52, .02), ncol=3, frameon=False)
    fig.subplots_adjust(left=.075, right=.985, top=.80, bottom=.245, wspace=.58)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
