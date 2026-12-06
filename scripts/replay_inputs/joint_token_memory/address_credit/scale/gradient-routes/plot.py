"""Visualize conditional sharing effects through training and at final exposure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUTES = {
    "full": ("Both paths", "#177982"),
    "query_only": ("Query state", "#405a9f"),
    "key_only": ("Key embedding", "#c76737"),
    "head_only": ("Neither shared path", "#676377"),
}
CONTRASTS = {
    "query_average": "Query path",
    "key_average": "Key path",
    "interaction": "Interaction",
}


def plot(summary, output):
    dataset = summary["panels"]["validation"]["ages"]
    steps = sorted(dataset, key=int)
    tokens = np.array(steps, dtype=float) * 1024 / 1e6
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.), width_ratios=(1, 1, 1.06))
    names = ("body_nll", "nll")
    for ax, metric, caption in zip(axes[:2], names, ("Decoder bypass", "Full model"), strict=True):
        for name, (label, color) in ROUTES.items():
            values = np.array([dataset[t]["metrics"][name][metric] for t in steps])
            baseline = np.array([dataset[t]["metrics"]["head_only"][metric] for t in steps])
            ax.plot(tokens, (baseline - values) * 1000, marker="o", color=color, label=label)
        ax.axhline(0, lw=.8, color="#7b8189")
        ax.set_title(caption, loc="left", weight="bold")
        ax.set_xlabel("Training targets (millions)")
        ax.set_ylabel("Gain over neither path (millinats/token)")
        ax.grid(axis="y", alpha=.25)
    final = dataset[steps[-1]]["contrasts"]["body"]
    ax = axes[-1]
    for row, (key, label) in enumerate(CONTRASTS.items()):
        one = final[key]
        lo, hi = np.array(one["source_seed_ci"]) * 1000
        value = 1000 * one["mean"]
        ax.hlines(row, lo, hi, color="#2b3c4b", lw=1.5)
        ax.scatter(value, row, color="#177982", s=36, zorder=3)
    ax.set_yticks(range(len(CONTRASTS)), list(CONTRASTS.values()))
    ax.set_ylim(2.5, -.5)
    ax.axvline(0, lw=.8, color="#7b8189")
    ax.set_title("Final decoder effects", loc="left", weight="bold")
    ax.set_xlabel("Gain (millinats/token)")
    ax.grid(axis="x", alpha=.2)
    fig.suptitle("Which shared gradients change next-token learning?", weight="bold", fontsize=16, y=.97)
    fig.text(.53, .89,
             "Only the auxiliary address gradient is routed. The normal language-model objective stays the same.",
             ha="center", color="#525b63")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.49, .02), ncol=4, frameon=False)
    fig.subplots_adjust(left=.085, right=.982, top=.80, bottom=.24, wspace=.50)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
