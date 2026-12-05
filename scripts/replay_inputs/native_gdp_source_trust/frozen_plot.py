"""Render the loss and confidence contrasts in the frozen GDP diagnosis."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def render(data, path, trajectory=None):
    selected = data["selected"]["signed_audit"]
    variants = [("gru_audit", "full", "Matched GRU", "#42688d"),
                ("signed_audit", "full", "Signed gate", "#a26038"),
                ("signed_audit", selected["cap"], "Signed gate, capped", "#00736d"),
                ("signed_audit", "erased", "Signed term removed", "#747b72")]
    roles = ["all", "2020q2_q3", "other_quarters", "under_half_point",
             "half_to_two_points", "at_least_two_points"]
    labels = ["All", "2020 Q2–Q3", "Other quarters", "<0.5", "0.5–2", "≥2"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "#fcfbf7",
                         "axes.facecolor": "#fcfbf7", "axes.spines.top": False, "axes.spines.right": False})
    rows = 3 if trajectory else 2
    fig, panels = plt.subplots(rows, 1, figsize=(10.2, 9.8 if trajectory else 7.2))
    axes = panels[:2]
    fig.subplots_adjust(left=.11, right=.975, top=.82 if trajectory else .78,
                        bottom=.09 if trajectory else .13, hspace=.47 if trajectory else .25)
    fig.text(.08, .955, "Large revisions exposed the signed gate’s confidence",
             fontsize=18, weight="bold", va="top")
    fig.text(.08, .89, "Frozen GDP checkpoints · capped only at the signed readout · no refitting",
             fontsize=10, va="top")
    x = np.arange(len(roles))
    for j, (arm, version, title, color) in enumerate(variants):
        for ax, metric in zip(axes, ("nll", "incorrect_confidence"), strict=True):
            scores = [data["held"][r]["metrics"][arm][version][metric] for r in roles]
            ax.bar(x + (j - 1.5) * .185, scores, width=.173, color=color, label=title, zorder=3)
    axes[0].set_ylabel("Log loss (nats per pair)")
    axes[1].set_ylabel("Mean confidence when wrong")
    axes[1].set_ylim(.48, 1)
    axes[0].set_xticks(x, [])
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("Forecast regime (left) and maximum revision in growth-rate points (right)")
    for ax in axes:
        ax.axvline(2.5, color=".7", lw=.8)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=4, frameon=False, fontsize=8.5)
    if trajectory:
        ax = panels[2]
        ages = sorted(trajectory, key=int)
        for key, (_, _, label, color) in zip(("gru","signed","cap","remove"), variants, strict=True):
            ax.plot(np.arange(len(ages)), [trajectory[a][key]["nll"] for a in ages],
                    "o-", color=color, lw=1.5, markersize=4)
        ax.set_title("Same frozen interventions at every saved checkpoint", loc="left",
                     fontsize=11, weight="bold")
        ax.set_xticks(np.arange(len(ages)), ages)
        ax.set_xlabel("Optimizer update")
        ax.set_ylabel("Held log loss")
        ax.grid(axis="y", alpha=.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("--trajectory", type=Path)
    a = p.parse_args()
    trajectory = json.loads(a.trajectory.read_bytes()) if a.trajectory else None
    render(json.loads(a.results.read_bytes()), a.image, trajectory)
