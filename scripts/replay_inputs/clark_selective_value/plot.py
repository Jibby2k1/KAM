"""Plot the coverage and safety trade-off and the evidence removal control."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    test = json.loads(args.results.read_text())["test"]
    arms = test["arms"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.15), layout="constrained")
    x = np.arange(2)
    for i, (name, label, color) in enumerate([
        ("literal", "Unique literal mention", "#147B73"),
        ("proximity", "Local context", "#5F549D"),
    ]):
        result = arms[name]
        c = result["counts"]
        bars = left.bar(x + (i - 0.5) * 0.24, [c["both_correct"], c["confident_false_merge"]],
                        0.22, label=label, color=color)
        left.bar_label(bars, padding=3, fontsize=10)
        n = result["paired_effect_n"]
        bars = right.bar(x + (i - 0.5) * 0.24,
                         [100 * c[f"paired_{t}_correct"] / n for t in ("sham", "removal")],
                         0.22, label=label, color=color)
        right.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=10)
    left.set_yticks(range(0, 21, 4))
    left.set_xticks(x, ["Both versions correct", "Different values\nreported as equal"])
    left.set(ylabel=f"Revision pairs (out of {test['pairs']})", ylim=(0, 22),
             title="More coverage came with false equality")
    right.set_xticks(x, ["Unrelated text removed", "Annotated evidence removed"])
    right.set(ylabel="Correct certifications (%)", ylim=(0, 88),
              title="Removing the evidence had a larger effect")
    for ax in (left, right):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.savefig(args.figure, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
