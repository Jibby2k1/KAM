"""Plot fixed-age development trajectories and primary paired estimates."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


GRADE = "26451042639370e9c8c1f0172287b4efc0545c5ccc8c4430b001e606c325ebb7"
INK, SUBTLE, GRID = "#1e2a3a", "#536479", "#e4ebef"
BASES = ("parent", "paired", "marginal", "shuffled")
ROUTES = ("top4-odd", "top4-silu")
COLORS = ("#64778b", "#00766c", "#4d7da8", "#a75b36")
MARKS = ("v", "o", "s", "^")
LABELS = ("Parent span", "Paired basis", "Marginal basis", "Shuffled pairing")
EFFECTS = (
    ("top4-odd.marginal.early", "Odd · paired − marginal", COLORS[2]),
    ("top4-odd.shuffled.early", "Odd · paired − shuffled", COLORS[3]),
    ("top4-silu.marginal.early", "SiLU · paired − marginal", COLORS[2]),
    ("top4-silu.shuffled.early", "SiLU · paired − shuffled", COLORS[3]),
    ("interaction.marginal.early", "Route interaction · marginal", "#8853a2"),
)


def style(axis, title, grid_axis):
    axis.set_title(title, color=INK, fontsize=14, fontweight="bold", loc="left", pad=10)
    axis.tick_params(length=0, labelcolor=INK, pad=6)
    axis.set_axisbelow(True)
    axis.grid(True, axis=grid_axis, color=GRID)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(payload, output):
    report = payload["analysis"]
    if tuple(report["routes"]) != ROUTES or tuple(report["candidate_bases"]) != BASES:
        raise ValueError("the registered basis and route order is required")
    present = np.asarray(report["evidence_present_gain_route_basis_age"], dtype=float)
    ages = report["exposures"]
    effects = report["paired_effects"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(15.9, 5.4), facecolor="white",
                                                 gridspec_kw={"width_ratios": [1, 1, 1.03]})
    figure.subplots_adjust(left=.064, right=.977, bottom=.19, top=.705, wspace=.59)
    figure.text(.042, .94, "Learning curves for four equal-rank write spaces",
                color=INK, fontsize=22, fontweight="bold")
    figure.text(.042, .876, "Natural Questions · 16 disjoint development articles · three fixed seed pairs",
                color=SUBTLE, fontsize=11)
    low, high = min(0., present.min()), max(0., present.max())
    margin = max(.09 * (high - low), .00025)
    for i, (axis, title) in enumerate(((left, "A  Top-four odd"), (middle, "B  Top-four SiLU"))):
        style(axis, title, "both")
        axis.set_xticks(ages)
        axis.set_ylim(low - margin, high + margin)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.axhline(0., linewidth=1.03, color="#74889f")
        axis.set_xlabel("Training article exposures", color=SUBTLE, labelpad=8)
        if i == 0:
            axis.set_ylabel("Evidence-present NLL gain (nats/token)", color=SUBTLE, labelpad=8)
        else:
            axis.tick_params(labelleft=False)
        for j, (color, marker, label) in enumerate(zip(COLORS, MARKS, LABELS, strict=True)):
            axis.plot(ages, present[i, j], label=label, color=color, marker=marker, markersize=4.5, linewidth=1.55)

    style(right, "C  Prespecified early comparisons", "x")
    right.set_yticks(range(len(EFFECTS)), [name for _, name, _ in EFFECTS])
    right.set_ylim(len(EFFECTS) - .55, -.55)
    right.set_xlabel("Paired gain difference (nats/token)", color=SUBTLE, labelpad=8)
    right.axvline(0., linewidth=1., color="#74889f")
    right.axvline(.02, linewidth=1.15, linestyle=(0, (4, 3)), color="#9c4e38")
    effect_lows, effect_highs = [0., .02], [0., .02]
    for row, (key, _, color) in enumerate(EFFECTS):
        entry = effects[key]
        value, (lo, hi) = entry["mean"], entry["paired_simultaneous_ci95"]
        effect_lows.append(lo)
        effect_highs.append(hi)
        right.errorbar(value, row, xerr=[[value-lo], [hi-value]], color=color,
                       capsize=3.3, marker="o", markersize=4.8, linewidth=1.5)
    effect_min, effect_max = min(effect_lows), max(effect_highs)
    width = effect_max - effect_min
    right.set_xlim(effect_min - .10 * width, effect_max + .1 * width)
    right.xaxis.set_major_locator(MaxNLocator(nbins=5))

    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, ncol=4, loc="upper left", bbox_to_anchor=(.064, .825),
                  frameon=False, fontsize=9, labelcolor=INK, borderaxespad=0)
    figure.text(.042, .067, "A and B show mean gains from each route’s initial state. C shows simultaneous paired 95% "
                "intervals for averages at ages 8 and 16. The dashed line is the +0.02 practical threshold.",
                color=SUBTLE, fontsize=9)
    figure.savefig(output.with_suffix(".png"), dpi=156, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                        "Title": "Natural Questions paired development learning curves"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("grade", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.grade.read_bytes()
    if sha256(raw).hexdigest() != GRADE:
        raise ValueError("this figure requires the exact completed development grade")
    plot(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
