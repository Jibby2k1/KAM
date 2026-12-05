"""Visualize native full-dimensional state motion and the causal front-end routes."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PAPER = "#fcfbf7"
INK = "#182738"
COLORS = {"state": "#00736d", "front": "#8e6637", "raw": "#5e657e"}
ENDPOINT = "4096"
ITEMS = (("raw", "Raw token\nembeddings"), ("front", "Front-end\ncontribution"),
         ("near_restore", "Restore\nnear source"), ("late_restore", "Restore\nlater"))


def trace(ax, final, lags):
    # The target position has its own category because its distance varies by word.
    x = np.asarray(lags)
    target = x[-1] + 15
    floor = 1e-9
    for vector, label in (("state", "GRU hidden state"), ("front", "Write into attention"), ("raw", "Raw token embedding")):
        for view, style in (("cue", "-"), ("sham", "--")):
            value = np.asarray(final[view][vector]["mean"])
            alpha = 1 if view == "cue" else .58
            ax.plot(x, np.maximum(value[:-1], floor), style, color=COLORS[vector], lw=1.8,
                    marker="o", ms=3.3, alpha=alpha, label=label if view == "cue" else None)
            ax.scatter(target, max(value[-1], floor), color=COLORS[vector], s=19,
                       alpha=alpha, marker="o" if view == "cue" else "x")
    counts = final["cue"]["state"]["count"]
    ax.axvline(x[-1] + 7.5, color="#9da9ad", lw=.8)
    ticks = (0, 8, 16, 24, 32, 48, 64, 80)
    ax.set_xticks([*ticks, target], [*(str(z) for z in ticks), "Target"])
    ax.set_xlabel(f"Bytes since first edited byte   (n = {counts[0]} at source, {counts[-2]} at +{lags[-1]})")
    ax.set_ylabel("Displacement ÷ clean vector length")
    ax.set_yscale("log")
    ax.set_ylim(4e-10, 5)
    ax.set_yticks([1, 1e-2, 1e-4, 1e-6, 1e-8])
    ax.legend(loc="upper right", bbox_to_anchor=(.87, 1), fontsize=8.2, frameon=False)
    ax.text(0, -.25, "Solid / ● cue edit      Dashed / × sham      Floor includes zeros",
            transform=ax.transAxes, fontsize=8.1)


def causal(ax, cells):
    compounds = ("recurrent/intact/dot", "local6/intact/dot")
    for i, (key, label, color) in enumerate(zip(compounds, ("GRU front", "Six-byte front"),
                                                 ("#00736d", "#6f7e9d"), strict=True)):
        row = cells[key][ENDPOINT]["causal_cue_excess"]["sum_per_article"]
        x = np.arange(len(ITEMS)) + (i - .5) * .29
        values = np.asarray([row[name]["by_seed"] for name, _ in ITEMS]) * 1000
        ax.bar(x, values.mean(1), color=color, width=.26, zorder=3, label=label)
        for j in range(3):
            ax.scatter(x + (j - 1) * .045, values[:, j], c=INK, s=11, alpha=.7, zorder=4)
    ax.axhline(0, color="#859599", lw=.7)
    ax.axvline(1.5, color="#9da9ad", lw=.7)
    ax.set_xticks(np.arange(len(ITEMS)), [label for _, label in ITEMS])
    ax.set_ylabel("Cue-specific effect (millinats/target byte)")
    ax.legend(loc="best", fontsize=8.2, frameon=False)


def plot(data, output):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
                        "axes.labelcolor": INK, "axes.edgecolor": "#98a5ae", "axes.spines.top": False,
                        "axes.spines.right": False, "axes.titleweight": "bold", "axes.facecolor": PAPER,
                        "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "xtick.color": INK,
                        "ytick.color": INK, "grid.color": "#dce2df"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.75, 5.03))
    fig.text(.066, .955, "Where does the earlier word stay available?", va="top", fontsize=21, fontweight="bold")
    fig.text(.066, .872, "Frozen cue-trained models replay the same WikiText examples after editing one older word.",
             va="top", fontsize=10.3, color="#496370")
    fig.subplots_adjust(left=.085, right=.976, top=.755, bottom=.235, wspace=.34)
    a.set_title("Follow the edit through the model", loc="left", pad=9)
    b.set_title("Swap the edit’s routes into attention", loc="left", pad=9)
    for ax in (a, b):
        ax.grid(axis="y", linewidth=.6)
    trace(a, data["cells"]["recurrent/intact/dot"][ENDPOINT]["geometry"], data["lags"])
    causal(b, data["cells"])
    fig.savefig(output, dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.image)
