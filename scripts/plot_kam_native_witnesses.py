#!/usr/bin/env python3
"""Plot the joined native evidence and generation audit from its numeric summary."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

METHODS = {
    "first_four": "First four · 1K",
    "lexical": "Blind BM25 · 1K",
    "conditioned": "Conditioned · 1K",
    "annotated": "Annotated · 1K",
    "full": "Full 20 · 8K",
}
INK = "#162333"
MUTED = "#46566b"
COVERAGE = "#899db7"
EM = "#00666b"
JOINT = "#8a4b0f"


def plot(summary, destination):
    data = json.loads(summary.read_bytes())
    assert data["protocol"] == "kam-native-visible-witness-audit-v1"
    outcomes = [data["results"][method]["all"] for method in METHODS]
    assert all(row["count"] == 116 for row in outcomes)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": "#c8d1dd",
                        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.75, 5.4), gridspec_kw={"width_ratios": [1.26, 1]})
    fig.subplots_adjust(left=.155, right=.974, top=.76, bottom=.26, wspace=.64)
    fig.text(.042, .945, "Evidence availability and MuSiQue generation", size=22, weight="bold")
    fig.text(.043, .884, "116 native question pairs  ·  Three paired checkpoints  ·  Protected attention", size=11.5, color=MUTED)
    rows = np.arange(len(METHODS))
    metrics = (
        ("All source witnesses visible", COVERAGE, -.22, [r["witness_availability"]["present"]["all_source_witnesses"] for r in outcomes]),
        ("Intact exact match", EM, 0., [r["metrics"]["answer_em_present"] for r in outcomes]),
        ("Joint exact", JOINT, .22, [r["metrics"]["pair_correct"] for r in outcomes]),
    )
    for name, color, offset, values in metrics:
        bars = left.barh(rows + offset, values, .18, color=color, label=name, zorder=3)
        left.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3.5, color=INK, fontsize=8)
    left.set_title("Same held-out pairs and reader weights", loc="left", pad=12, size=12, weight="bold")
    left.set_yticks(rows, list(METHODS.values()))
    left.invert_yaxis()
    left.set_xlim(0, 1.12)
    left.set_xticks([0, .25, .5, .75, 1.])
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(.042, .088), ncol=3, frameon=False,
               handlelength=1.25, columnspacing=1.35, fontsize=9.4)
    left.set_xlabel("Share of questions or seed–question outcomes", labelpad=9)

    effects = data["matched_differences"]
    comparison = (("conditioned_vs_lexical", "Conditioned vs BM25", 0.),
                  ("annotated_vs_full", "Annotated 1K vs full 8K", 1.2))
    for key, label, y in comparison:
        for metric, color, offset in (("answer_em_present", EM, -.17), ("pair_correct", JOINT, .17)):
            value = effects[key]["all"]["paired"][metric]
            delta = 100 * value["mean_delta"]
            lo, hi = [100 * v for v in value["paired_family_bootstrap95_given_seeds"]]
            right.errorbar(delta, y + offset, xerr=[[delta - lo], [hi - delta]], fmt="o", color=color,
                           elinewidth=2.2, markersize=6., capsize=3., zorder=3)
            right.annotate(f"{delta:+.1f}", (hi, y + offset), xytext=(5, 0), textcoords="offset points",
                           va="center", color=color, size=9, weight="bold")
    right.set_title("Paired change in generation", loc="left", pad=12, size=12, weight="bold")
    right.set_yticks([y for _, _, y in comparison], [label for _, label, _ in comparison], fontsize=9.5)
    right.set_ylim(1.8, -.6)
    right.set_xlim(-12, 34)
    right.set_xticks([-10, 0, 10, 20, 30])
    right.axvline(0, color="#8391a5", linewidth=1.1, zorder=1)
    right.set_xlabel("Percentage-point difference · paired 95% interval", labelpad=9)
    for ax in (left, right):
        ax.grid(axis="x", color="#e3e9f0", linewidth=.8, zorder=0)
        ax.tick_params(axis="both", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.text(.043, .048, "Joint exact requires a correct intact answer and exact rejection of its incomplete partner. The annotated and full prompts differ in length and distractors.",
             color=MUTED, size=8.8)
    fig.savefig(destination, dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.summary, args.output)
