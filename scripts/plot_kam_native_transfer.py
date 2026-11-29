#!/usr/bin/env python3
"""Plot choice-order effects and native answerability by true context status."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_kam_evidence_transfer import GRID, NAVY, ORANGE, TEAL, load


def plot(folder, output):
    choice = load(folder, "quality-transfer-summary.json")["outcomes"]["all"]["evidence_effect"]
    native = load(folder, "mu-native-answerability-summary.json")["outcomes"]["8192"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": NAVY, "axes.titlecolor": NAVY,
                         "xtick.color": NAVY, "ytick.color": NAVY, "text.color": NAVY})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=.18, right=.97, top=.73, bottom=.24, wspace=.34)
    fig.suptitle("Evidence-loss transfer on native tasks", x=.035, y=.955, ha="left", fontsize=20, weight="bold")
    fig.text(.035, .845, "Intact four-option articles and paired incomplete multihop contexts", color="#506477", fontsize=11)

    left.set_title("QuALITY accuracy gain", loc="left", fontsize=13, weight="bold", pad=12)
    left.axvline(0, color="#8596A6", linewidth=1)
    pairs = (("flash_flash", "Flash → Flash"), ("flash_protected", "Flash → Protected"),
             ("protected_flash", "Protected → Flash"), ("protected_protected", "Protected → Protected"))
    for at, (key, _) in enumerate(pairs):
        for metric, dy, color, marker in (("original_order", -.14, TEAL, "o"), ("rotation_mean", .14, ORANGE, "s")):
            row = choice[key][metric]
            mid = 100 * row["mean_delta"]
            lo, hi = (100*x for x in row["paired_family_bootstrap95_given_seeds"])
            left.plot((lo, hi), (at+dy, at+dy), color=color, linewidth=1.8, solid_capstyle="round")
            left.scatter([mid], [at+dy], color=color, marker=marker, s=30, zorder=3)
    left.set(yticks=range(4), yticklabels=[p[1] for p in pairs], ylim=(3.5, -.5), xlim=(-3.2, 14.0))
    left.set_xlabel("Paired change (percentage points)")
    left.legend(handles=[Line2D([0], [0], color=c, marker=m, label=s) for c, m, s in (
        (TEAL, "o", "Original order"), (ORANGE, "s", "Balanced over four orders"))],
        loc="upper center", bbox_to_anchor=(.46, -.19), ncols=2, frameon=False, fontsize=8.8)

    right.set_title("MuSiQue-Full answerability at 8K", loc="left", fontsize=12.3, weight="bold", pad=12)
    right.axhline(50, color="#8596A6", linewidth=1)
    positions = (0, 1)
    for labels, metric, dx, color in (("Supported version", "accuracy_present", -.17, TEAL),
                                      ("Incomplete version", "accuracy_missing", .17, ORANGE)):
        values = [100*native[mode]["all"]["evidence"][metric] for mode in ("flash", "protected")]
        right.bar([x+dx for x in positions], values, width=.28, color=color, label=labels, zorder=2)
        for x, y in zip(positions, values, strict=True):
            right.text(x+dx, max(y+2, 2), f"{y:.1f}", ha="center", va="bottom", color=color, fontsize=9)
    right.set(xticks=positions, xticklabels=("Flash inference", "Protected inference"), ylim=(0, 112), xlim=(-.5, 1.5))
    right.set_ylabel("Per-label accuracy (%)")
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncols=2, frameon=False, fontsize=8.8)
    left.grid(axis="x", color=GRID, linewidth=.75)
    right.grid(axis="y", color=GRID, linewidth=.75)
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#A8B6C2")
        axis.tick_params(length=0, labelsize=9)
    fig.text(.035, .047, "Left shows training → inference on 452 questions with article-paired 95% intervals. Right shows 66 pairs after endpoint supervision. Both use three seeds.",
             fontsize=8.9, color="#506477")
    fig.savefig(output, dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.results, args.output)
