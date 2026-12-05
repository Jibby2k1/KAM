"""Plot memory transfer over frozen neural learning trajectories."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

AGES = ("256", "1024", "4096")
INK = "#182738"
PAPER = "#fcfbf7"
ARMS = ("dot", "kam", "live_qk")
LABELS = ("Widened dot", "Identity KAM", "SiLU Q/K KAM")
COLORS = ("#42688d", "#00736d", "#9d623f")


def figure(data, output):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#98a5ae", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.facecolor": PAPER,
                         "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "xtick.color": INK,
                         "ytick.color": INK, "grid.color": "#dce2df"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.35, 5.0))
    fig.text(.066, .954, "A predictive memory added to frozen language models", fontsize=20.5,
             fontweight="bold", va="top")
    fig.text(.066, .871, "Every byte counts. All gates are selected on separate validation articles.",
             fontsize=10.2, color="#496370", va="top")
    fig.subplots_adjust(left=.095, right=.969, top=.75, bottom=.19, wspace=.32)
    for ax, title in ((a, "How much does the gate help during learning?"),
                      (b, "Which final comparisons explain the gain?")):
        ax.set_title(title, loc="left", pad=10, fontsize=10.7)
        ax.axhline(0, color="#87999b", lw=.75)
        ax.grid(axis="y", linewidth=.6)
        ax.set_ylabel("Gain over frozen model (millinats per byte)")
    x = np.arange(len(AGES))
    for i, (arm, label, color) in enumerate(zip(ARMS, LABELS, COLORS, strict=True)):
        for front, style in (("local6", "-"), ("recurrent", "--")):
            values = np.asarray([data["cells"][f"{front}/{arm}"][z]["panel"]["fresh"]["all"]
                                 ["gain_from_native"]["neural_gate"]["by_seed"] for z in AGES]) * 1000
            a.plot(x + (i - 1) * .035, values.mean(1), style, color=color, lw=1.75, marker="o",
                   ms=3.9, label=label if front == "local6" else None, alpha=1 if front == "local6" else .69)
    a.set_xticks(x, ("256", "1,024", "4,096"))
    a.set_xlabel("Backbone optimizer updates")
    a.legend(loc="best", fontsize=8.3, frameon=False)
    a.text(0, -.25, "Solid six-byte front      Dashed GRU front", transform=a.transAxes, fontsize=8.5)
    groups = ("count_gate", "neural_constant", "neural_gate", "rotated")
    x = np.arange(len(groups))
    mode = data["cells"]["local6/dot"]["4096"]["panel"]["fresh"]["all"]["gain_from_native"]
    raw = np.asarray([mode[name]["by_seed"] for name in groups]) * 1000
    b.bar(x, raw.mean(1), width=.63, color=("#5e7280", "#6d7891", "#00736d", "#a86436"), zorder=3)
    for i in range(raw.shape[1]):
        b.scatter(x + (i - 1) * .09, raw[:, i], c=INK, alpha=.62, s=14, zorder=4)
    b.set_xticks(x, ("Count gate", "One weight", "Neural gate", "Rotated"))
    b.set_xlabel("Final widened dot with a six-byte front")
    fig.savefig(output, dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    figure(json.loads(a.summary.read_text()), a.output)
