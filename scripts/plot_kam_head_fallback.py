#!/usr/bin/env python3
"""Plot dense head allocation and held-book next-token loss."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

LAYOUTS = ("whole_layers", "groups_up_to_4", "groups_all_layers")
ROWS = ("dense", "whole_layers", "groups_up_to_4", "groups_all_layers", "protected")
LABELS = ("Full dense", "Whole layers", "Groups, 4 mixed", "Groups, 12 mixed", "All protected")
COLORS = ("#7b8898", "#2c4a6a", "#388e80", "#2665a1", "#b16b52")


def plot(layout_path, score_path, output):
    layout = json.loads(layout_path.read_text())
    scores = json.loads(score_path.read_text())
    assert scores["selection_sha256"] == hashlib.sha256(layout_path.read_bytes()).hexdigest()
    assert len(scores["books"]) == 8 and scores["timing"] is not None
    heat = [[len(heads) for heads in layout["schedules"][row]["dense_heads"]] for row in LAYOUTS]
    benchmarks = scores["metrics"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 150,
                         "text.color": "#233143", "axes.labelcolor": "#233143", "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, (top, bottom) = plt.subplots(2, figsize=(10, 6.6), gridspec_kw={"height_ratios": (1, 1.4)})
        fig.subplots_adjust(left=.27, right=.94, top=.76, bottom=.15, hspace=.8)
        fig.text(.038, .94, "Where to place the same dense attention budget", fontsize=19, weight="bold")
        fig.text(.038, .88, "SmolLM2-135M · locked on eight books and scored on eight separate PG-19 books")
        colormap = ListedColormap(["#eceff4", "#aac5d8", "#5b8fb0", "#25476a"])
        norm = BoundaryNorm([-1.5, 1.5, 4.5, 7.5, 10.5], colormap.N)
        image = top.imshow(heat, cmap=colormap, norm=norm, aspect="auto")
        top.set_yticks(range(3), LABELS[1:4])
        top.set_xticks([0, 4, 9, 14, 19, 24, 29], [1, 5, 10, 15, 20, 25, 30])
        top.set_xlabel("Layer")
        top.set_title("Dense query heads in each layer", loc="left", pad=8)
        top.tick_params(axis="y", length=0)
        scale = fig.colorbar(image, ax=top, ticks=[0, 3, 6, 9], fraction=.034, pad=.03)
        scale.ax.tick_params(length=0)
        bottom.axvline(0, color="#8c97a0", linewidth=1, linestyle="--")
        for i, (policy, color) in enumerate(zip(ROWS, COLORS, strict=True)):
            info = benchmarks[policy]
            estimate = info["paired_nll_vs_whole_layer"]
            low, high = info["paired_book_bootstrap95"]
            bottom.errorbar(estimate, len(ROWS)-i-1, xerr=[[estimate-low], [high-estimate]],
                            fmt="o", color=color, linewidth=1.5, capsize=3, zorder=3)
        bottom.set_yticks(range(len(ROWS)), LABELS[::-1])
        bottom.set(xlim=(-.058, .096), ylim=(-.65, 4.65), xlabel="NLL change vs. whole layers (nats/token)")
        bottom.set_title("Live loss on the eight held-out books", loc="left", pad=12)
        bottom.xaxis.grid(color="#e7ebf0")
        bottom.tick_params(axis="y", length=0)
        bottom.spines["left"].set_visible(False)
        fig.text(.038, .034, "The three hybrid policies each use 135 dense layer–head pairs. Lower NLL is better.",
                 color="#546275", fontsize=9.2)
        fig.savefig(output, dpi=160, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "live", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plot(args.selection, args.live, args.output)
