"""Visualize held lookup and the older field's imprint across training."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from report import AGES, FRONTS, SEEDS, load

PAPER = "#fcfbf7"
INK = "#172738"
FRONT_COLOR = {"local": "#646281", "recurrent": "#006a63"}


def curve(data, ax, key, case, ylabel):
    ticks = np.arange(len(AGES))
    for front in FRONTS:
        color = FRONT_COLOR[front]
        for opt, style in (("answer", "--"), ("pointer", "-")):
            rows = 100 * np.array([[data[str(s)][front]["held"]["arms"]["dot"][opt][age][case][key]
                                   for age in AGES] for s in SEEDS])
            for i, row in enumerate(rows):
                ax.scatter(ticks + (i - 1) * .04, row, alpha=.23, s=9, color=color)
            ax.plot(ticks, rows.mean(0), "o", ls=style, color=color, mfc=PAPER, lw=2, ms=4.5)
    if key == "pointer_top1":
        ax.axhline(25, color="#7d878b", lw=.8)
        ax.annotate("One of four slots", (.05, 25), (0, 3), textcoords="offset points", fontsize=8, color="#566b73")
    ax.set_ylim(-5, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(ticks, ["0", "64", "256", "1,024", "4,096"])
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linewidth=.6)


def signal(data, ax):
    xs = np.arange(11)
    # Information can travel in the earlier front state. Use the same actual activation axes across ages.
    for front in FRONTS:
        for age, style in (("256", ":"), ("1024", "--"), ("4096", "-")):
            values = [[data[str(s)][front]["signal"]["arms"]["dot"]["pointer"][age]["lag"][str(l)]["relative"]
                       for l in xs] for s in SEEDS]
            ax.plot(xs, np.mean(values, 0), color=FRONT_COLOR[front], ls=style, lw=2.
                    if age == "4096" else 1.4)
    ax.axvspan(6.5, 10.3, color="#e0efea", zorder=0)
    ax.text(8.42, .93, "Beyond local window", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8.5, color="#3c6163")
    ax.set_xlim(-.25, 10.3)
    ax.set_xticks(xs)
    ax.set_xlabel("Tokens since the single-field edit")
    ax.set_ylabel("State distance ÷ mean state norm")
    ax.grid(axis="y", linewidth=.6)
    handles = [mpl.lines.Line2D([], [], ls=ls, color=INK, lw=1.1, label=label)
               for ls, label in ((":", "256 updates"), ("--", "1,024"), ("-", "4,096"))]
    ax.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=8, handlelength=1.4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.20)


def donor(data, ax, front):
    interventions = ("native", "query_patch", "filler_patch", "donor")
    labels = ("Recipient", "Donor state\nat query", "Donor state\nat filler", "Native donor")
    values = np.array([[data[str(s)][front]["held"]["arms"]["dot"]["pointer"]["4096"]["mechanism"]["both_long"][i][metric]
                        for metric in ("donor_pointer_both", "donor_both")]
                       for s in SEEDS for i in interventions]).reshape(3, len(interventions), 2) * 100
    x = np.arange(len(labels))
    for k, (label, color) in enumerate((("Donor's exact record", "#00736d"), ("Both donor answers", "#41637e"))):
        bars = ax.bar(x + .28 * (k - .5), values[:, :, k].mean(0), width=.24, label=label, color=color, zorder=3)
        for j, bar in enumerate(bars):
            high = max(bar.get_height(), values[:, j, k].max())
            ax.text(bar.get_x() + bar.get_width()/2, high + 2., f"{bar.get_height():.0f}",
                    ha="center", va="bottom", fontsize=8.4)
        for i, rows in enumerate(values[:, :, k]):
            ax.scatter(x + .28 * (k - .5) + .038 * (i - 1), rows, alpha=.8, s=10, color="#162b42", zorder=4)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.4, handlelength=1.2)
    ax.grid(axis="y", linewidth=.6)
    ax.set_ylabel("Both worlds agree with donor (%)")


def figure(data, image):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#98a5ae", "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.facecolor": PAPER, "figure.facecolor": PAPER,
        "xtick.color": INK, "ytick.color": INK, "grid.color": "#dce2df",
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4))
    fig.text(.078, .956, "Can the model keep a field in memory across a gap?",
             fontsize=23, fontweight="bold", ha="left", va="top")
    fig.text(.078, .903, "Same widened-dot decoder, same learning examples, three paired fits. Held field combinations.",
             fontsize=10.5, color="#465b68", ha="left", va="top")
    fig.subplots_adjust(left=.091, right=.968, top=.823, bottom=.135, wspace=.26, hspace=.49)
    a, b, c, d = axes.flat
    for ax, name in ((a, "Old field at lags seen during training"), (b, "Old record field beyond the local window"),
                     (c, "What remains of a single edited field"), (d, "Does transplanting the state change the answer?")):
        ax.set_title(name, loc="left", pad=9, fontsize=10.9)
    curve(data, a, "pointer_top1", "short", "Exact token selected (%)")
    curve(data, b, "pointer_top1", "record_long", "Exact token selected (%)")
    signal(data, c)
    donor(data, d, "recurrent")
    handles = [mpl.lines.Line2D([], [], color=FRONT_COLOR[k], lw=2.3, label=name)
               for k, name in (("local", "Local six-token mixer"), ("recurrent", "Gated recurrence"))]
    handles += [mpl.lines.Line2D([], [], color=INK, linestyle=sty, lw=1.4, label=label)
                for sty, label in (("--", "Answer loss only"), ("-", "Also supervise position"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .024), ncol=4, frameon=False)
    fig.savefig(image, dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("image", type=Path)
    a = p.parse_args()
    figure(load(a.data), a.image)
