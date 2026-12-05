"""Render the measured geometry, learning curves and held reliability intervention."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

AGES = ("0", "16", "64", "128", "256", "512")
NAMES = {"product": "Signed product", "additive": "Additive", "gru": "Scalar GRU"}
COLORS = {"product": "#00736d", "additive": "#a86436", "gru": "#42688d"}
PAPER = "#fcfbf7"
INK = "#182738"


def trajectory(ax, data):
    x = np.arange(len(AGES))
    for a in NAMES:
        record = [data["trajectory"][a][z]["native"]["regret"]["crossed"] for z in AGES]
        estimate = np.array([p["mean"] for p in record])
        lower, upper = np.array([p["seed_95_interval"] for p in record]).T
        ax.plot(x, estimate, "o-", ms=4, lw=1.9, label=NAMES[a], c=COLORS[a])
        ax.fill_between(x, np.maximum(lower, 8e-5), upper, alpha=.13, color=COLORS[a])
    fixed = data["control_regret"][str(data["selected_forgetting"])]["crossed"]
    ax.axhline(fixed, c="#84919a", ls="--", lw=1.25, label="Fixed forgetting")
    ax.set_yscale("log")
    ax.set_xticks(x, AGES)
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Excess next-state loss (nats)")
    ax.legend(frameon=False, fontsize=8.1)


def geometry(ax, data):
    examples = {a: data["trajectory"][a]["512"]["geometry"] for a in NAMES}
    pooled = examples["product"]
    prev = np.array(pooled["prior_oracle"][1])
    ix = np.abs(prev - .76).argmin()
    x = pooled["new_reliability"]
    ax.plot(x, pooled["next_oracle"][1][ix], c=INK, ls="--", lw=1.4, label="Exact filter")
    for a, row in examples.items():
        ax.plot(x, row["next_fitted"][1][ix], c=COLORS[a], lw=1.85, label=NAMES[a])
    ax.axhline(.5, c="#9dabaf", lw=.7)
    ax.set_xlabel("Reliability of the same contrary report")
    ax.set_ylabel("Predicted probability of the old state")
    ax.set_title(f"Same history, old-state probability {prev[ix]:.2f}", loc="left", pad=10)
    ax.legend(frameon=False, fontsize=8.1)


def intervention(ax, data):
    t = np.arange(5)
    cases = ((None, None, "Exact filter", INK, "--"),
             ("product", "native", "Signed product", COLORS["product"], "-"),
             ("product", "only", "Product terms only", "#638343", ":"),
             ("product", "drop", "Product terms removed", "#956a89", "-"),
             ("gru", "native", "Scalar GRU", COLORS["gru"], "-"))
    for a, m, label, color, style in cases:
        out = data["oracle_edit"] if a is None else [v["mean"] for v in data["trajectory"][a]["512"][m]["edit"]]
        ax.plot(t, out, style, lw=1.8, marker="o", ms=3.4, c=color, label=label)
    ax.set_xticks(t)
    ax.set_xlabel("Reports after the edit")
    ax.set_ylabel("Probability shift toward the report")
    ax.legend(frameon=False, fontsize=7.8, loc="center right")


def shift(ax, data):
    names = (*NAMES, "fixed")
    x = np.arange(3)
    for i, a in enumerate(names):
        p = ("seen", "crossed", "shifted")
        if a == "fixed":
            y = [data["control_regret"][str(data["selected_forgetting"])][r] for r in p]
        else:
            y = [data["trajectory"][a]["512"]["native"]["regret"][r]["mean"] for r in p]
        ax.bar(x + .19 * (i - 1.5), np.array(y) * 1000, width=.165, color=COLORS.get(a, "#84919a"),
               label=NAMES.get(a, "Fixed forgetting"), zorder=3)
    ax.set_xticks(x, ("Seen combinations", "Held combinations", "Beyond fit range"))
    ax.set_ylabel("Excess loss (millinats / prediction)")
    ax.legend(frameon=False, fontsize=7.9)


def plot(data, output):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.7, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#98a5ae", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.facecolor": PAPER,
                         "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "xtick.color": INK,
                         "ytick.color": INK, "grid.color": "#dce2df"})
    fig, axes = plt.subplots(2, 2, figsize=(12.25, 8.15))
    fig.text(.067, .954, "What teaches a model to revise its belief?", fontsize=22,
             fontweight="bold", va="top")
    fig.text(.067, .899, "Same report sequence and next-state labels. Five paired seeds. Exact filtering sets the reference.",
             fontsize=10.3, color="#496370", va="top")
    fig.subplots_adjust(left=.085, right=.973, top=.81, bottom=.097, hspace=.53, wspace=.31)
    titles = ("Learning on held confidence–revision combinations", "",
              "What happens when one report becomes reliable?", "Transfer beyond the training range")
    for ax, title in zip(axes.flat, titles, strict=True):
        if title:
            ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="y", linewidth=.6)
    trajectory(axes[0, 0], data)
    geometry(axes[0, 1], data)
    intervention(axes[1, 0], data)
    shift(axes[1, 1], data)
    fig.savefig(output, dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_bytes()), args.figure)
