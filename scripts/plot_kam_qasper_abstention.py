#!/usr/bin/env python3
"""Plot the native rejection benefit and answer F1 cost of one threshold."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from prepare_kam_qasper_abstention import PANELS, SEEDS, read


def points(rows, split):
    denominator = PANELS[split]["native_unanswerable"] * len(SEEDS)
    return ([100*r["supported_f1_loss"] for r in rows],
            [100*r["new_native_abstentions"]/denominator for r in rows])


def render(choice, outcome, destination):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), sharey=True, layout="constrained")
    fig.suptitle("QASPER abstention from a single first-token margin", fontsize=15, fontweight="bold")
    arms = (("dev", choice["cutoffs"], "Calibration papers", "#4e7894"),
            ("test", outcome["diagnostic_retrospective_sweep"], "Fresh papers · retrospective curve", "#6b568e"))
    max_loss = max(4, 100*next(r["supported_f1_loss"] for r in arms[1][1] if r["threshold"] == choice["threshold"])+.4)
    y_max = 6.
    for ax, (split, rows, title, color) in zip(axes, arms, strict=True):
        selected = next(r for r in rows if r["threshold"] == choice["threshold"])
        x, y = points(rows, split)
        x_sel, y_sel = points([selected], split)
        ax.step(x, y, where="post", color=color, linewidth=1.8)
        ax.scatter(x_sel, y_sel, s=54, color=color, edgecolor="white", linewidth=.85, zorder=4,
                   label="Locked threshold", clip_on=False)
        ax.set(xlim=(-.04, max_loss), title=title, xlabel="Supported answer F1 loss budget (points)")
        ax.grid(color="#e0e6ed", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", frameon=False)
        y_max = max(y_max, *(v for u, v in zip(x, y, strict=True) if u <= max_loss))
    axes[0].set(ylabel="Additional correct abstention (percentage points)", ylim=(-.2, 1.16*y_max))
    fig.savefig(destination, dpi=185)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("choice", "result", "figure"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(read(args.choice), read(args.result), args.figure)
