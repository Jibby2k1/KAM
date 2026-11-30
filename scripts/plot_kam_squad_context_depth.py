#!/usr/bin/env python3
"""Plot paired answerability direction at the two matched target positions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def render(report, destination):
    widths = (1024, 4096, 8192)
    modes = (("tail-32", "32-query Flash"), ("flash", "Full Flash"))
    heads = (("original_margin", "First-token margin", "#126470"),
             ("paired_only", "Paired-only probe", "#97390a"))
    positions = (("first", "target first", "--", "o"), ("last", "target last", "-", "s"))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    figure.subplots_adjust(top=.81, bottom=.22, wspace=.13, left=.1, right=.98)
    figure.suptitle("Moving the same evidence toward the question", x=.1, y=.97, ha="left", fontsize=17, weight="bold")
    figure.text(.1, .9, f"{report['pairs']} paired prompts across {report['articles']} SQuAD articles · three frozen checkpoints",
                color="#364652", fontsize=10)
    for axis, (mode, title) in zip(axes, modes, strict=True):
        for i, (head, label, color) in enumerate(heads):
            for j, (position, position_label, line, marker) in enumerate(positions):
                rows = [report["conditions"][f"{n}-{position}-{mode}"]["directions"][head] for n in widths]
                means = [r["article_mean"] for r in rows]
                bounds = [r["article_bootstrap95_given_seeds"] for r in rows]
                error = [[m-low for m,(low,_) in zip(means, bounds, strict=True)],
                         [high-m for m,(_,high) in zip(means, bounds, strict=True)]]
                x = [k + .042*(2*i+j-1.5) for k in range(len(widths))]
                axis.errorbar(x, means, yerr=error, color=color, linestyle=line, marker=marker,
                              ms=4, lw=1.55, capsize=2.5, label=f"{label}, {position_label}")
        axis.set(title=title, ylim=(.39,1.), xlim=(-.15,2.15), xticks=range(len(widths)), xticklabels=("1K", "4K", "8K"))
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.axhline(.5, color="#59636a", lw=.75, alpha=.6)
    axes[0].set_ylabel("Correct answerability ordering")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
                  bbox_to_anchor=(.54,.015), fontsize=9)
    figure.savefig(destination, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    render(json.loads(args.summary.read_bytes()), args.figure)
