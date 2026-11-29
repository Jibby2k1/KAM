#!/usr/bin/env python3
"""Plot the paired effect of evidence labels with protected inference fixed."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare_kam_evidence_loss import PROTOCOL, read

PANELS = (("4096", "musique", "MuSiQue · 4K"), ("8192", "musique", "MuSiQue · 8K"),
          ("4096", "hotpot", "HotpotQA · 4K"), ("8192", "hotpot", "HotpotQA · 8K"),
          ("8192", "fresh_hotpot", "Fresh HotpotQA · 8K"))
STYLES = (("flash", "Flash training", "#9B5B24"), ("protected", "Protected training", "#166B81"))


def plot(report, output):
    assert report["protocol"] == PROTOCOL
    height = np.arange(len(PANELS))
    fig, ax = plt.subplots(figsize=(8.3, 4.0), layout="constrained")
    ax.axhspan(len(PANELS) - 1.45, len(PANELS) - .55, color="#ECF2F6", zorder=0)
    ax.axvline(0, color="#748595", linewidth=1, zorder=1)
    for shift, (arm, label, color) in zip((-.14, .14), STYLES, strict=True):
        values, interval = [], []
        for width, domain, _ in PANELS:
            results = report["outcomes"][width]["retrieval"][domain]["scores"]["all"]["paired"]
            row = results[f"{arm}-evidence_protected_minus_{arm}-control_protected"]["mirrored"]
            values.append(100 * row["mean_delta"])
            interval.append([100 * v for v in row["paired_family_bootstrap95_given_seeds"]])
        mean = np.asarray(values)
        lower, upper = np.asarray(interval).T
        y = height + shift
        ax.hlines(y, lower, upper, color=color, linewidth=1.4)
        ax.vlines(lower, y - .05, y + .05, color=color, linewidth=1.4)
        ax.vlines(upper, y - .05, y + .05, color=color, linewidth=1.4)
        ax.scatter(mean, y, color=color, s=33, label=label)
    ax.set_yticks(height, [name for _, _, name in PANELS], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Evidence loss effect on mirrored accuracy (percentage points)")
    ax.set_title("Evidence loss under protected inference", loc="left", pad=13, fontsize=13)
    ax.grid(axis="x", color="#E6EBF0", linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), frameon=False, ncols=2)
    for side in ("right", "top", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(read(a.summary), a.output)
