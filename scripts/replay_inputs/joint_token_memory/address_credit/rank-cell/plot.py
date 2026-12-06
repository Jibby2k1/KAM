"""Compare hard-list stability and answer retention over training."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = {"positive": ("Correct labels", "#1d7c85"), "dot": ("Dot", "#393e59"),
        "sham": ("Shifted labels", "#b95e39")}


def plot(results, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(10.5, 6.5))
    for b, band in enumerate(("near", "far")):
        panel = results["panels"][band]
        ages = sorted(panel, key=int)
        exposure = 1024 * np.array(ages, dtype=float) / 1e6
        axes[0, b].set_title(f"{band.capitalize()} shortlist", loc="left", weight="bold")
        for arm, (name, color) in ARMS.items():
            metrics = [panel[t]["metrics"][arm] for t in ages]
            median = [x["strict_radius_quantiles"][1] for x in metrics]
            radius_plot = axes[0, b]
            radius_plot.plot(exposure, median, marker="o", color=color, label=name)
            lower = [x["strict_radius_quantiles"][0] for x in metrics]
            upper = [x["strict_radius_quantiles"][2] for x in metrics]
            radius_plot.fill_between(exposure, lower, upper, color=color, alpha=.09)
            retention = axes[1, b]
            values = [100*x["targeted_hit_preservation"] if x["targeted_hit_preservation"] is not None
                      else np.nan for x in metrics]
            retention.plot(exposure, values, marker="o", color=color)
        random = [[panel[t]["metrics"][arm]["random_hit_preservation"] for t in ages] for arm in ARMS]
        if all(value == 1. for series in random for value in series):
            axes[1, b].axhline(100., color="#667076", linestyle="--")
        else:
            for series, (_, color) in zip(random, ARMS.values(), strict=True):
                axes[1, b].plot(exposure, 100 * np.array(series, dtype=float), color=color, linestyle="--")
        axes[1, b].set_xlabel("Supervised training tokens (millions)")
        axes[1, b].set_ylim(82, 102)
        for ax in axes[:, b]:
            ax.grid(alpha=.18)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Query distance to nearest tie")
    axes[1, 0].set_ylabel("Correct value still selected (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for style, name in (("-", "Closest-face move"), ("--", "Equal-length random move")):
        handles.append(plt.Line2D([0], [0], color="#667076", linestyle=style))
        labels.append(name)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.55, .028), ncol=3, frameon=False)
    fig.suptitle("A shortlist can change and still carry the right value", y=.958, weight="bold", fontsize=15)
    fig.text(.53, .906, "Bands cover the middle 80% of query distances without identical-key boundary ties.",
             ha="center", color="#535b63")
    fig.subplots_adjust(left=.12, right=.982, top=.83, bottom=.19, hspace=.27, wspace=.23)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
