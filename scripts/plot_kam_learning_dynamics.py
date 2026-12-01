#!/usr/bin/env python3
"""Plot two matched Markov length-transfer interventions from their receipts."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

COLOR = {"navy": "#142332", "teal": "#007674", "amber": "#aa5527", "violet": "#594d9a",
         "grid": "#dce6e8", "paper": "#f8fbfa", "label": "#3e5261"}


def curve(axis, cells, widths, label, color, marker):
    mean = np.array([cells[str(w)]["mean"] for w in widths])
    interval = np.array([cells[str(w)]["paired95"] for w in widths])
    axis.plot(widths, mean, color=color, marker=marker, linewidth=2.4, label=label, zorder=3)
    axis.fill_between(widths, interval[:, 0], interval[:, 1], color=color, alpha=.15)


def plot(phase, curriculum, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": COLOR["navy"], "axes.labelcolor": COLOR["label"],
                         "xtick.color": COLOR["label"], "ytick.color": COLOR["label"]})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5.85), dpi=145, sharey=True)
    figure.patch.set_facecolor(COLOR["paper"])
    figure.subplots_adjust(left=.085, right=.96, bottom=.20, top=.72, wspace=.18)
    figure.text(.085, .9, "What transfers beyond the training context?", fontsize=21, fontweight="bold")
    figure.text(.085, .85, "Same learned-bank decoder · exact Markov posterior targets · three paired fit seeds",
                fontsize=10.8, color=COLOR["label"])
    values = phase["results"]["K1"]["4096"]
    widths = (64, 128, 192, 256)
    for mode, label, color, mark in (("absolute", "Fixed absolute", "amber", "s"),
                                     ("jitter", "Randomized offsets", "teal", "o"),
                                     ("rotary", "Rotary", "violet", "^")):
        curve(left, {w: cell[mode]["oracle_kl"] for w, cell in values.items()}, widths, label, COLOR[color], mark)
    left.set_title("Vary position encoding", loc="left", fontsize=14, fontweight="bold", pad=20)
    left.set_xticks(widths)
    left.set_ylabel("KL from exact next-state probabilities (nats)")
    values = curriculum["results"]["K1"]["4096"]["test"]
    widths = (64, 128, 256, 384, 512)
    for mode, label, color, mark in (("short", "Supervise through 64", "teal", "o"),
                                     ("mixed", "Supervise through 128", "violet", "^")):
        curve(right, {w: cell[mode] for w, cell in values.items()}, widths, label, COLOR[color], mark)
    right.set_title("Vary labeled history, match absolute phases", loc="left", fontsize=14, fontweight="bold", pad=20)
    right.set_xticks(widths)
    for axis in (left, right):
        axis.set_facecolor(COLOR["paper"])
        axis.set_yscale("log")
        axis.set_ylim(.00075, .64)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        axis.set_xlabel("Visible tokens at evaluation", labelpad=11)
        axis.grid(axis="y", color=COLOR["grid"], linewidth=.85)
        axis.tick_params(axis="both", length=0, pad=6)
        for edge in ("top", "right", "left", "bottom"):
            axis.spines[edge].set_visible(False)
        axis.legend(loc="lower right", framealpha=.94, facecolor=COLOR["paper"], edgecolor=COLOR["grid"])
    figure.text(.085, .052, "Fixed checkpoint after 4,096 updates. Shading shows 95% intervals over held-out Markov episodes.",
                fontsize=9.4, color=COLOR["label"])
    figure.savefig(output, dpi=145, facecolor=figure.get_facecolor())
    plt.close(figure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", type=Path)
    p.add_argument("curriculum", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(json.loads(a.phase.read_text()), json.loads(a.curriculum.read_text()), a.output)
