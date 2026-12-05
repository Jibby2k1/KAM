"""Plot measured raw-token learning, held token roles and slot movement."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch
import numpy as np

from report import AGES, REGIMES, SEEDS, open_receipts

COLORS = {"historical": "#51566b", "anchor": "#a45615", "iid_full": "#00736d"}
LABELS = {"historical": "Historical labels", "anchor": "12.5% uniform anchors",
          "iid_full": "Fully independent labels"}
PAPER = "#fcfbf7"
INK = "#172738"


def theme():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#98a5ae",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.facecolor": PAPER, "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
        "xtick.color": INK, "ytick.color": INK, "grid.color": "#dce2df",
    })


def subtitle(fig, title, detail):
    fig.text(.07, .955, title, fontsize=23, fontweight="bold", ha="left", va="top")
    fig.text(.07, .904, detail, fontsize=10.5, color="#465b68", ha="left", va="top")


def vals(data, r, a, m, panel, key, ages=AGES):
    return np.array([[data[str(s)][r]["held"]["arms"][a][m][age][panel][key] for age in ages]
                     for s in SEEDS])


def curve(data, ax, key, field, reference=None):
    ages = np.arange(len(AGES))
    for r in REGIMES:
        for m in ("answer", "pointer"):
            ys = vals(data, r, "dot", m, "64", key) * 100
            style = {"color": COLORS[r], "linestyle": "-" if m == "pointer" else "--"}
            ax.plot(ages, ys.mean(0), "o", **style, markerfacecolor=PAPER,
                    linewidth=2.1, markersize=4.5, zorder=4)
            for i, v in enumerate(ys):
                ax.scatter(ages + (i - 1) * .037, v, color=COLORS[r], s=9, alpha=.22, zorder=3)
    if reference:
        ax.axhline(reference[0], color="#71838c", lw=.9, alpha=.7, zorder=2)
        ax.annotate(reference[1], (0.12, reference[0]), (0, 2), textcoords="offset points",
                    fontsize=8.3, color="#546970")
    ax.set_xticks(ages, labels=("0", "64", "256", "1,024", "4,096"))
    ax.set_xlim(-.2, 4.15)
    ax.grid(axis="y", linewidth=.6)
    ax.set_xlabel("Optimizer updates", labelpad=6)
    ax.set_ylabel(field)


def draw_held_example(axis):
    axis.set_axis_off()
    axis.set_xlim(0, 4.05)
    axis.set_ylim(0, 1.85)
    field_labels = ["both", "field 1", "field 2", "neither"]
    for step, row_y in enumerate((1.04, .1)):
        for slot in range(4):
            role = (slot + 1 - step) % 4
            correct = role == 0
            x = .02 + slot
            box = FancyBboxPatch((x, row_y), .88, .39, boxstyle="round,pad=.018,rounding_size=.06",
                                 facecolor="#00736d" if correct else "#e4ece9", edgecolor="none")
            axis.add_patch(box)
            axis.text(x+.44, row_y+.197, field_labels[role], ha="center", va="center",
                      color="white" if correct else INK, fontsize=9, fontweight="bold" if correct else "normal")
    axis.text(.02, 1.58, "Original order", fontsize=8.9)
    axis.text(.02, .64, "The same records shifted one slot", fontsize=8.9)


def read_comparison(data, axis):
    values = [
        [vals(data, "iid_full", "dot", "answer", panel, "accuracy")[:, -1].mean(),
         reference,
         vals(data, "iid_full", "dot", "answer", panel, "forced_gold_acc", ("4096",))[:, -1].mean(),
         vals(data, "iid_full", "dot", "answer", panel, "forced_sham_acc", ("4096",))[:, -1].mean()]
        for panel, reference in (("64", .5), ("unbalanced", .8))
    ]
    positions = np.arange(4)
    for i, row in enumerate(values):
        offset = -.17 if i == 0 else .17
        bars = axis.bar(positions + offset, np.array(row) * 100, width=.29,
                        color="#517387" if i == 0 else "#55a492",
                        label="Balanced" if i == 0 else "Unbalanced", zorder=3)
        axis.bar_label(bars, labels=[f"{v * 100:.0f}" for v in row], padding=2, fontsize=7.5)
    axis.set_xticks(positions, ("Native", "Majority", "Force gold", "Force sham"), fontsize=8.7)
    axis.set_yticks((0, 25, 50, 75, 100))
    axis.set_ylim(0, 126)
    axis.set_ylabel("Accuracy per input (%)")
    axis.grid(axis="y", linewidth=.6)
    axis.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.2, handlelength=1.1, columnspacing=1.1)


def learning(data, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.9))
    subtitle(fig, "Learning to look at records in raw tokens",
             "The same small dot-attention decoder saw three label distributions, with or without a gold-position training signal.")
    fig.subplots_adjust(left=.086, right=.97, top=.82, bottom=.105, wspace=.29, hspace=.46)
    a, b, c, d = axes.flat
    a.set_title("Find the exact value token", loc="left", pad=9)
    curve(data, a, "pointer_top1", "Exact pointer accuracy (%)", (25, "Uniform slot choice"))
    b.set_title("Predict the correct answer", loc="left", pad=9)
    curve(data, b, "accuracy", "Accuracy per input (%)", (50, "Suffix-only ceiling"))
    b.set_ylim(min(44, b.get_ylim()[0]), max(56, b.get_ylim()[1]))
    c.set_title("Reading the right value rescues the answer", loc="left", pad=9)
    read_comparison(data, c)
    d.set_title("What a record move controls", loc="left", pad=9)
    draw_held_example(d)
    d.text(.02, -0.02, "The query, answer and surrounding tokens stay fixed.", fontsize=8.9, color="#546970")
    handles = [mpl.lines.Line2D([], [], color=COLORS[r], lw=2.5, label=LABELS[r]) for r in REGIMES]
    handles.extend(mpl.lines.Line2D([], [], color=INK, lw=1.5, linestyle=sty, label=label)
                   for sty, label in (("--", "Answer loss only"), ("-", "Also supervise position")))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.51, .024), ncol=5,
               frameon=False, columnspacing=1.35, fontsize=9)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def agg(data, regime, objective, age, metric):
    return np.mean([data[str(s)][regime]["orbit"]["arms"]["dot"][objective][age][metric]
                    for s in SEEDS], axis=0)


def geometry(data, path):
    fig = plt.figure(figsize=(13.5, 7.4))
    grid = fig.add_gridspec(2, 5, left=.102, right=.905, top=.77, bottom=.115, hspace=.7, wspace=.38)
    subtitle(fig, "Where attention goes as the model trains",
             "One raw dot-attention decoder family. The same held records move through all four physical slots.")
    ages = ("0", "64", "256", "1024", "4096")
    cmap = mpl.colors.LinearSegmentedColormap.from_list("sea", ["#f6f4eb", "#92c8ba", "#005453"])
    for col, age in enumerate(ages):
        top = fig.add_subplot(grid[0, col])
        image = top.imshow(agg(data, "iid_full", "pointer", age, "slot_matrix")[-1],
                           norm=Normalize(0, 1), cmap=cmap, interpolation="nearest")
        top.set_title(f"{int(age):,} updates", fontsize=10, pad=8)
        for i in range(4):
            for j in range(4):
                v = image.get_array()[i, j]
                top.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.9,
                         color="white" if v > .65 else INK)
        top.set_xticks(range(4), labels=range(1, 5))
        top.set_yticks(range(4), labels=range(1, 5))
        top.set_xlabel("Slot attended to", fontsize=8.7)
        if col == 0:
            top.set_ylabel("Slot with matching record", fontsize=9)
        top.tick_params(length=0, labelsize=8)
        low = fig.add_subplot(grid[1, col])
        means = agg(data, "iid_full", "pointer", age, "head_role_mass").reshape(8, 4)
        shares = np.column_stack((means, 1 - means.sum(1)))
        low.imshow(np.clip(shares, 0, 1), norm=Normalize(0, 1), cmap=cmap, aspect="auto", interpolation="nearest")
        low.axhline(3.5, color=PAPER, lw=2)
        low.set_xticks(range(5), labels=("Both", "1 only", "2 only", "Neither", "Other"), rotation=45, ha="right")
        low.set_yticks(range(8), labels=("L1 H1", "L1 H2", "L1 H3", "L1 H4", "L2 H1", "L2 H2", "L2 H3", "L2 H4")
                       if col == 0 else ("",) * 8)
        low.tick_params(length=0, labelsize=8)
        for ax in (top, low):
            for border in ax.spines.values():
                border.set_visible(False)
    fig.text(.103, .815, "Final-layer attention among the four possible value tokens", fontsize=11, fontweight="bold")
    fig.text(.103, .445, "Every head’s attention by token role", fontsize=11, fontweight="bold")
    fig.text(.103, .407, "Independent-label training with position supervision. Three seeds averaged.", fontsize=9.2, color="#546970")
    cax = fig.add_axes((.921, .26, .012, .485))
    fig.colorbar(image, cax=cax, ticks=(0, .25, .5, .75, 1), label="Attention fraction")
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("media", type=Path)
    a = p.parse_args()
    theme()
    data = open_receipts(a.receipts)
    learning(data, a.media / "raw-label-learning.png")
    geometry(data, a.media / "raw-label-routing.png")
