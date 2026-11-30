#!/usr/bin/env python3
"""Plot paired effects of moving and copying spans within the same QASPER papers."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from prepare_kam_qasper_sufficiency import read


def plot(report, output):
    arms = (("BM25 move", "bm25", "move"), ("BM25 copy", "bm25", "copy"),
            ("Uniform move", "uniform", "move"), ("Uniform copy", "uniform", "copy"))
    figure, axes = plt.subplots(1, 2, figsize=(9.1, 3.3), sharey=True, layout="constrained")
    figure.patch.set_facecolor("#fbfbfe")
    for ax, metric, title in zip(axes, ("answer_f1", "abstained"),
                                ("Supported answer F1", "Correct native abstention"), strict=True):
        ax.set_facecolor("#fbfbfe")
        for index, (label, selector, layout) in enumerate(arms):
            stat = report["analysis"][selector][metric][f"{layout}_minus_its_original"]
            center = 100 * stat["article_mean"]
            low, high = (100 * value for value in stat["article_bootstrap95_given_seeds"])
            color = "#a25228" if layout == "move" else "#24659c"
            ax.errorbar(center, index, xerr=[[center-low], [high-center]], fmt="o", color=color, capsize=4)
        ax.axvline(0, color="#61708a", lw=1, alpha=.75)
        ax.set_title(title, loc="left", fontsize=13, color="#1d2b44", weight="bold")
        ax.set_xlabel("Change from original layout (percentage points)", fontsize=8.5, color="#364863")
        ax.xaxis.set_major_locator(MultipleLocator(4))
        ax.grid(axis="x", color="#d3dce8", alpha=.65)
        ax.set_yticks(range(len(arms)), [r[0] for r in arms])
        ax.tick_params(axis="both", labelsize=9, length=0, colors="#364863")
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    figure.suptitle("Copying reduced the F1 loss on matched QASPER papers",
                    fontsize=14, color="#1d2b44", weight="bold")
    figure.savefig(output, dpi=170, facecolor=figure.get_facecolor())
    plt.close(figure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(read(args.summary), args.output)
