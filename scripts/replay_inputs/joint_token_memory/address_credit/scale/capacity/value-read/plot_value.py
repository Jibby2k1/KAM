"""Visualize how the geometric vote advantage splits across retrieval outcomes."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PAIRS = (("rust", "192"), ("rust", "288"), ("go", "192"), ("go", "288"))
TERMS = (("common_vote", "Both retrieve the token", "#176c75"),
         ("gained_hit_vote", "Only correct labels retrieve it", "#ac6242"),
         ("lost_hit_vote", "Only dot retrieves it", "#807098"))


def plot(data, output):
    panels = [data["panels"][width]["contrasts_vs_native"][role]["multiple"]
              for role, width in PAIRS]
    labels = [f"{role.title()} · {width}" for role, width in PAIRS]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for ax in axes:
        ax.axvline(0, color="#999b9e", linestyle="--", linewidth=1)
        ax.grid(axis="x", alpha=.2)
        ax.set_yticks(y, labels)
        ax.set_xlabel("Difference vs FineWeb-Edu (nats/token)")
        ax.spines[["top", "right"]].set_visible(False)
    for i, (term, label, color) in enumerate(TERMS):
        x = [panel[term] for panel in panels]
        lo, hi = np.array([r["ci"] for r in x]).T
        row = y + (i - 1)*.19
        axes[0].hlines(row, lo, hi, color=color, linewidth=1.7)
        axes[0].scatter([r["mean"] for r in x], row, color=color, s=23, label=label, zorder=3)
    x = [p["common_minus_changed"] for p in panels]
    lo, hi = np.array([r["ci"] for r in x]).T
    axes[1].axvspan(-.005, .005, alpha=.10, color="#7d8790", label="Preregistered effect band")
    axes[1].hlines(y, lo, hi, color="#223a50", linewidth=1.7)
    axes[1].scatter([r["mean"] for r in x], y, color="#223a50", s=27, zorder=3)
    axes[0].set_title("Which retrieval outcome changes the vote?")
    axes[1].set_title("Shared hits minus changed hits")
    axes[0].invert_yaxis()
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), frameon=False, fontsize=9)
    fig.suptitle("The geometric vote on repeated-token lexical misses", fontsize=16)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(json.loads(args.summary.read_text()), args.output)
