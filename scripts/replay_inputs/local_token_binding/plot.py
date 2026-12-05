"""Show what local binding changes in learning, attention and causal dependence."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from report import AGES, SEEDS, TAPS, load

INK = "#172738"
PAPER = "#fcfbf7"
COLORS = {"local": "#00736d", "delayed": "#51566b"}


def trace(data, taps, seed, loss):
    return data[str(seed)][taps]["held"]["arms"]["dot"][loss]


def learning(data, ax, key, title):
    age_axis = np.arange(len(AGES))
    for tap in TAPS:
        for loss, style in (("answer", "--"), ("pointer", "-")):
            vals = 100 * np.array([[trace(data, tap, seed, loss)[age]["64"][key] for age in AGES]
                                  for seed in SEEDS])
            for i, row in enumerate(vals):
                ax.scatter(age_axis + (i - 1) * .045, row, alpha=.25, s=10, color=COLORS[tap])
            ax.plot(age_axis, vals.mean(0), "o", color=COLORS[tap], ls=style, mfc=PAPER, lw=2, ms=4.8)
    ax.set_title(title, loc="left", pad=9)
    ax.set_xticks(age_axis, ["0", "64", "256", "1,024", "4,096"])
    ax.set_ylim(-6, 108)
    ax.set_yticks((0, 25, 50, 75, 100))
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Inputs with exact token (%)" if key == "pointer_top1" else "Pairs with both answers correct (%)")
    ax.grid(axis="y", linewidth=.65)


def move(data, ax):
    ax.set_axis_off()
    ax.set_title("Does attention move with the record?", loc="left", pad=9)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("sea", ["#f6f4eb", "#92c8ba", "#005453"])
    for tap, x in zip(TAPS, (.07, .56), strict=True):
        child = ax.inset_axes([x, .03, .385, .79])
        slot = np.mean([trace(data, tap, seed, "pointer")["4096"]["movement"]["fresh"]["slot_matrix"][-1]
                        for seed in SEEDS], axis=0)
        child.imshow(slot, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for i, row in enumerate(slot):
            for j, val in enumerate(row):
                child.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                           color="white" if val > .65 else INK)
        child.set_xticks(range(4), range(1, 5))
        child.set_yticks(range(4), range(1, 5))
        child.set_title("Adjacent tokens" if tap == "local" else "Distant tokens", fontsize=9, pad=7)
        child.set_xlabel("Slot attended to", fontsize=8.5)
        if tap == "local":
            child.set_ylabel("Correct record's slot", fontsize=8.5)
        child.tick_params(length=0, labelsize=8)
        for spine in child.spines.values():
            spine.set_visible(False)


def ablations(data, ax):
    interventions = ("query", "query_sham", "gold", "sham")
    labels = ("Remove at\nquery", "Remove at\nfiller", "Remove at\ncorrect value", "Remove at\nwrong value")
    ys = [100 * np.mean([trace(data, "local", seed, "pointer")["4096"]["remove_mixer"][k]
                        for seed in SEEDS], axis=0) for k in interventions]
    ys = np.array(ys)
    xs = np.arange(len(ys))
    ax.set_title("Where the adjacent-token state matters", loc="left", pad=9)
    for i, (label, color) in enumerate((("Both answers correct", "#00736d"), ("Both positions correct", "#517387"))):
        bars = ax.bar(xs + .3 * (i - .5), ys[:, i], width=.26, label=label, color=color, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in ys[:, i]], fontsize=8, padding=2)
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 124)
    ax.set_yticks((0, 25, 50, 75, 100))
    ax.set_ylabel("Held pairs correct (%)")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="y", linewidth=.65)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = load(a.receipts)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#98a5ae",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.facecolor": PAPER, "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
        "xtick.color": INK, "ytick.color": INK, "grid.color": "#dce2df",
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.4))
    fig.text(.077, .954, "Combining neighboring tokens changes what attention learns",
             fontsize=21, fontweight="bold", ha="left", va="top")
    fig.text(.077, .902, "Widened dot decoder with the same parameters, optimizer, and data. Three paired fits.",
             fontsize=10.5, color="#465b68", ha="left", va="top")
    fig.subplots_adjust(left=.091, right=.969, top=.823, bottom=.13, wspace=.23, hspace=.45)
    top1, both, slots, ablate = axes.flat
    learning(data, top1, "pointer_top1", "Find the exact value token")
    learning(data, both, "both", "Read both opposite-answer versions")
    move(data, slots)
    ablations(data, ablate)
    handles = [mpl.lines.Line2D([], [], color=c, lw=2.2, label="Adjacent tokens" if t == "local" else "Distant tokens")
               for t, c in COLORS.items()]
    handles += [mpl.lines.Line2D([], [], color=INK, lw=1.4, linestyle=line, label=label)
                for line, label in (("--", "Answer loss only"), ("-", "Also supervise position"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.51, .03), ncol=4, frameon=False)
    fig.savefig(a.output, dpi=185)
