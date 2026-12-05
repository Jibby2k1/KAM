"""Show held learning, paired cache value, and the learned prefix gate."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

AGES = ("0", "64", "256", "1024", "4096")
ARMS = ("dot", "kam", "live_qk")
LABELS = ("Widened dot", "Identity KAM", "SiLU Q/K KAM")
INK = "#182738"
PAPER = "#fcfbf7"
COLOR = ("#466784", "#00736d", "#a86436")


def panel(ax, name, result):
    x = np.arange(len(AGES))
    legends = (("ordinary", "native", "Ordinary prediction", "#687584"),
               ("ordinary", "count_gate", "Fixed count gate", "#42688d"),
               ("real", "correct", "Joint training", "#00736d"),
               ("rotated", "rotated", "Joint rotated", "#a86436"))
    for mode, scoring, label, color in legends:
        values = np.asarray([result["models"][name][z]["held"]["confirm"]["all"]["loss"][mode][scoring]["by_seed"]
                             for z in AGES])
        ax.plot(x, values.mean(1), "o-", color=color, lw=1.6, ms=3.7, label=label)
    ax.set_xticks(x, ("0", "64", "256", "1,024", "4,096"))
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Unselected held NLL (nats/byte)")
    ax.legend(loc="best", fontsize=8.2, frameon=False)


def result_panel(ax, data):
    ages = AGES[1:]
    x = np.arange(len(ages))
    for i, (arm, label) in enumerate(zip(ARMS, LABELS, strict=True)):
        y = [data["models"][arm][z]["held"]["confirm"]["all"]["comparison"]["real_vs_ordinary_count_gate"] for z in ages]
        values = np.asarray([r["by_seed"] for r in y]) * 1000
        ax.plot(x + (i - 1) * .04, values.mean(1), "o-", color=COLOR[i], label=label, lw=1.8, ms=3.7)
        for j in range(3):
            ax.scatter(x + (i - 1) * .04, values[:, j], s=9, c=COLOR[i], alpha=.4)
    ax.axhline(0, color="#859599", lw=.7)
    ax.axhline(3, color="#a48755", lw=.8, ls="--", label="Registered mean floor")
    ax.set_xticks(x, ("64", "256", "1,024", "4,096"))
    ax.text(0, -.255, "At initialization, the fixed gate is already calibrated.",
            transform=ax.transAxes, fontsize=8.1)
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Joint gain over fixed gate (millinats/byte)")
    ax.legend(loc="best", fontsize=8.2, frameon=False)


def dose(ax, data):
    age = data["models"]["dot"]["4096"]
    cells = np.asarray(age["gates"]["real"]).mean(0)
    static = np.asarray(data["fixed_count_gate"])
    total = np.stack((cells, static))
    keep = (cells > .0002) | (static > .03125)
    keep[[2, 4]] = True
    keep[0] = False
    # Show populated and interpretable feature states. The outer category includes more matches.
    idx = np.flatnonzero(keep)
    tick = [f"{(v - 1) // 4}{'+' if (v-1)//4 == 5 else ''} · {((v-1)%4)+1}{'+' if (v-1)%4 == 3 else ''}" for v in idx]
    for j, (label, c) in enumerate((("Joint read", COLOR[1]), ("Fixed count gate", COLOR[0]))):
        x = np.arange(len(idx)) + (j - .5) * .30
        ax.bar(x, total[j, idx], width=.26, color=c, label=label, zorder=3)
        if j == 0:
            for row in age["gates"]["real"]:
                ax.scatter(x, np.asarray(row)[idx], c=INK, alpha=.45, s=10, zorder=4)
    ax.set_xticks(np.arange(len(idx)), tick, rotation=25)
    ax.set_ylim(0, .81)
    ax.set_xlabel("Bytes into partial word · number of proposed bytes")
    ax.set_ylabel("Probability given to cache")
    ax.legend(loc="best", fontsize=8.2, frameon=False)


def plot(data, output):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#98a5ae", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.facecolor": PAPER,
                         "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "xtick.color": INK,
                         "ytick.color": INK, "grid.color": "#dce2df"})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.8, 5.18))
    fig.text(.051, .955, "What changes when the memory read is trained with the model?", fontsize=22,
             fontweight="bold", va="top")
    fig.text(.051, .868, "Same ordinary next-byte targets. Final evaluation on 128 further WikiText article components.",
             fontsize=10.8, color="#496370", va="top")
    fig.subplots_adjust(left=.064, right=.978, top=.745, bottom=.225, wspace=.43)
    for ax, title in ((a, "How does ordinary prediction improve?"), (b, "Does joint training beat a fixed gate?"),
                      (c, "When did the fitted gate trust memory?")):
        ax.set_title(title, loc="left", pad=10, fontsize=10.7)
        ax.grid(axis="y", linewidth=.6)
    panel(a, "dot", data)
    result_panel(b, data)
    dose(c, data)
    fig.savefig(output, dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.image)
