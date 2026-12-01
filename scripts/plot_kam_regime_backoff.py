#!/usr/bin/env python3
"""Plot paired expected-loss differences from the archive-backoff result JSON."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter


COHORTS = (("return", "Return"), ("drifting-return", "Drifting return"), ("novel", "Novel"))
POLICIES = (
    ("archive", "Archive alone", "#9c470b", "s"),
    ("static-midpoint", "50/50 mixture", "#5b6477", "D"),
    ("global-posterior", "Global posterior", "#24558a", "^"),
    ("selected-mixture", "Fixed-share mixture", "#006e64", "o"),
)
INK = "#172539"
MUTED = "#435368"
GRID = "#dce5ee"


def plot(summary, output):
    cohorts = summary["result"]
    if summary["protocol"] != "kam-ld12-stationary-archive-backoff-v1" or summary["share"] is None:
        raise ValueError("Expected archive-backoff results with a selected mixture.")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "svg.fonttype": "none",
        "svg.hashsalt": "kam-regime-backoff",
    })
    fig, (early, overall) = plt.subplots(1, 2, figsize=(9.6, 4.5), sharey=True)
    fig.subplots_adjust(left=.162, right=.982, top=.715, bottom=.23, wspace=.19)
    fig.text(.035, .935, "Forecast loss relative to stationary", fontsize=18, weight="bold")
    fig.text(.035, .887, "Held-out synthetic sequences  ·  LD12-E019", color=MUTED)

    legend = [Line2D([], [], color=color, marker=marker, linewidth=1.4, markersize=5,
                     label=label) for _, label, color, marker in POLICIES]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.025, .813),
               ncol=4, frameon=False, handlelength=1.7, columnspacing=1.7)

    panels = (
        (early, "repeat32", "Early repeat windows"),
        (overall, "overall_expected", "Full sequences"),
    )
    for ax, metric, title in panels:
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=8)
        ax.axvline(0, color=MUTED, linewidth=1, zorder=2)
        ax.grid(axis="x", color=GRID, linewidth=.65)
        ax.set_axisbelow(True)
        ax.set_ylim(2.46, -.46)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.tick_params(axis="both", length=0, pad=7, labelcolor=MUTED, labelsize=9)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        for divider in (.5, 1.5):
            ax.axhline(divider, color=GRID, linewidth=.65, zorder=1)
        for row, (cohort, _) in enumerate(COHORTS):
            deltas = cohorts[cohort]["versus_stationary"]
            for index, (policy, _, color, marker) in enumerate(POLICIES):
                effect = deltas[policy][metric]
                value = effect["delta"]
                low, high = effect["interval"]
                offset = (index - 1.5) * .16
                interval_y = row + offset + .023
                ax.hlines(interval_y, low, high, color=color, linewidth=1.25, zorder=3)
                ax.vlines([low, high], interval_y - .019, interval_y + .019,
                          color=color, linewidth=.9, zorder=3)
                ax.plot(value, row + offset - .035, marker=marker, color=color, markersize=3.4,
                        markeredgewidth=0, zorder=4)
        ax.margins(x=.075)
    early.set_yticks(range(len(COHORTS)), [label for _, label in COHORTS])
    overall.tick_params(labelleft=False)

    fig.text(.572, .118, "Difference in expected NLL (nats/token)  ·  Lower is better",
             ha="center", weight="bold", fontsize=9)
    fig.text(.035, .066, "Markers show paired mean differences. Lines show 95% bootstrap intervals within each cohort.",
             fontsize=8.5, color=MUTED)
    fig.text(.035, .034, "Early windows cover 32 steps after each of the two later change points. In Novel, these introduce new regimes.",
             fontsize=8.5, color=MUTED)

    is_svg = output.suffix.lower() == ".svg"
    metadata = {"Date": None, "Title": "Forecast loss relative to stationary"} if is_svg else None
    fig.savefig(output, dpi=160, metadata=metadata, facecolor="white")
    plt.close(fig)
    if is_svg:
        output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.result.read_text()), args.output)
