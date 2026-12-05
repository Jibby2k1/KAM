"""Plot held prediction, inferred trust and a controlled source disagreement."""
from argparse import ArgumentParser
import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from source import AGES


PAPER = "#fcfbf7"
INK = "#182738"
TEAL = "#00736d"
BLUE = "#42688d"
OCHRE = "#a86436"


def line(ax, x, track, color, label):
    center = [v["mean"] for v in track]
    low, high = np.array([v["seed_95_interval"] for v in track]).T
    ax.plot(x, center, "o-", c=color, label=label, lw=1.8, ms=4)
    ax.fill_between(x, low, high, color=color, alpha=.13)


def prediction(ax, data):
    x = np.arange(len(AGES))
    for arm, c in (("signed", TEAL), ("gru", BLUE)):
        trajectory = [data["tracks"][arm][str(z)]["held"]["crossed"]["all"]["regret"] for z in AGES]
        line(ax, x, trajectory, c, "Signed gate" if arm == "signed" else "Matched GRU")
    ax.axhline(data["controls"]["crossed"]["badge_only"]["all"], c=OCHRE, ls="--", lw=1.1, label="Badge-only filter")
    ax.set_xticks(x, AGES)
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Excess next-state loss (nats)")
    ax.legend(frameon=False, fontsize=8.5)


def trust(ax, data):
    x = np.arange(len(AGES))
    for case, c in (("all", TEAL), ("hidden", BLUE), ("disputed", OCHRE)):
        trajectory = [data["tracks"]["signed"][str(z)]["held"]["crossed"][case]["trust_mae_to_marginal"] for z in AGES]
        line(ax, x, trajectory, c, case.capitalize())
    ax.set_xticks(x, AGES)
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Mean absolute trust error")
    ax.legend(frameon=False, fontsize=8.5)


def responses(ax, data):
    x = np.arange(len(AGES))
    for arm, c in (("signed", TEAL), ("gru", BLUE)):
        t = [data["tracks"][arm][str(z)]["edit"]["response"][0] for z in AGES]
        line(ax, x, t, c, "Signed gate" if arm == "signed" else "Matched GRU")
    ax.axhline(data["exact_edit"]["response"][0], c=INK, ls="--", label="Exact oracle")
    ax.axhline(0, c="#9ca8af", lw=.7)
    ax.set_xticks(x, AGES)
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Probability shift toward the report")
    ax.legend(frameon=False, fontsize=8.5)


def example(ax, data):
    t = np.arange(-4, 5)
    views = (("Audit succeeds", 1, TEAL), ("Audit fails", 0, OCHRE))
    checkpoint = data["tracks"]["signed"][str(AGES[-1])]["edit"]
    for label, j, c in views:
        ax.plot(t, checkpoint["examples_trust"][1][j], "o-", c=c, label=label, lw=1.8, ms=4)
        ax.plot(t, data["exact_edit"]["trace_trust"][1][j], ls="--", c=c,
                lw=1.35, label=f"{label}, oracle")
    ax.axvline(0, c="#9ca8af", lw=.75)
    ax.set_xticks(t, ("−4", "−3", "−2", "−1", "Edit", "+1", "+2", "+3", "+4"))
    ax.set_ylim(.47, .94)
    ax.set_xlabel("Reports relative to the edited audit")
    ax.set_ylabel("Inferred reliability of the edited source")
    ax.legend(frameon=False, fontsize=8.2, ncol=2, loc="lower right")


def plot(data, output):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.7, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#98a5ae", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.facecolor": PAPER,
                         "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "xtick.color": INK,
                         "ytick.color": INK, "grid.color": "#dce2df"})
    fig, a = plt.subplots(2, 2, figsize=(12.25, 8.15))
    fig.text(.067, .954, "Can a model learn which source to trust?", fontsize=22, fontweight="bold", va="top")
    fig.text(.067, .899, "Five paired seeds. Source reliability is hidden. Verified audits sometimes contradict the public badge.",
             fontsize=10.2, color="#496370", va="top")
    fig.subplots_adjust(left=.085, right=.974, top=.81, bottom=.094, hspace=.53, wspace=.31)
    headings = ("Next-fact prediction on held combinations", "How inferred trust improves with training",
                "Response to the same contradictory report", "One held history with the audit changed")
    for ax, title in zip(a.flat, headings, strict=True):
        ax.set_title(title, loc="left", pad=9)
        ax.grid(axis="y", linewidth=.6)
    for ax, fun in zip(a.flat, (prediction, trust, responses, example), strict=True):
        fun(ax, data)
    fig.savefig(output, dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(json.loads(a.summary.read_bytes()), a.output)
