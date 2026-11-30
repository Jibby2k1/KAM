#!/usr/bin/env python3
"""Render the paired QMSum evidence and generation scorecard for the course."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = (("head-tail", "Head and tail"), ("bm25", "BM25"), ("dense-additive", "E5 additive"),
           ("dense-coverage", "E5 greedy"), ("oracle", "Annotated oracle"))
INK = "#1c2833"
MUTED = "#506576"
COLORS = ("#778d9a", "#40657c", "#40657c", "#176d68", "#a45725")


def plot(source, target):
    data = json.loads(source.read_text())
    assert data["protocol"] == "kam-qmsum-overlength-aspect-coverage-v1"
    assert data["n"] == 59 and data["meetings"] == 30
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(9.8, 4.2), facecolor="#fbfaf7")
    figure.subplots_adjust(left=.21, right=.95, bottom=.21, top=.73, wspace=.20)
    figure.text(.06, .91, "Evidence coverage and summary quality", fontsize=18,
                fontweight="bold", color=INK)
    figure.text(.06, .83, "59 QMSum questions · 30 meetings · same 2,048-token budget and Flash reader",
                fontsize=10, color=MUTED)
    for axis, (metric, title, limits, integer) in zip(axes, (
        ("minimum_span", "Least-covered span (%)", (0, 104), True),
        ("rouge_l", "Summary ROUGE-L", (18, 32), False),
    ), strict=True):
        axis.set_facecolor("#fbfaf7")
        axis.set_xlim(*limits)
        axis.set_ylim(-.6, len(METHODS)-.4)
        axis.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=10)
        axis.grid(axis="x", color="#dbe4e8", alpha=.8, linewidth=.7)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=9)
        for place, ((arm, _), color) in enumerate(zip(METHODS, COLORS, strict=True)):
            pos=len(METHODS)-place-1
            stats=data["metrics"][arm][metric]
            middle=100*stats["mean"]
            lower,upper=(100*x for x in stats["ci95_document"])
            axis.hlines(pos, lower, upper, color=color, linewidth=2.3, alpha=.75)
            axis.scatter(middle,pos,s=38,color=color,zorder=3)
            text=f"{middle:.1f}{'%' if integer else ''}"
            axis.annotate(text, (upper,pos), xytext=(6,0), textcoords="offset points",
                          color=INK, fontsize=8.5, va="center")
    axes[0].set_yticks(list(reversed(range(len(METHODS)))), [name for _,name in METHODS], color=INK)
    figure.text(.06,.07,"Points are means. Lines are 95% intervals from resampling meetings.",
                color=MUTED,fontsize=9)
    figure.savefig(target,dpi=160,facecolor=figure.get_facecolor())
    plt.close(figure)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    plot(args.summary,args.output)
