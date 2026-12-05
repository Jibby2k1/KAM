"""Visualize the exact source-basis geometry of removed-view protection."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


GRADE = "45be2b5c222f86ad1ff7cc33bbc547a5c9fc8c3832d9f9d34d8fcf843dcbc5a3"
INK, SUBTLE, GRID = "#1e2a3a", "#536479", "#e4ebef"
SURVIVE, SHARED, SHAM = "#00766c", "#7593ae", "#a65a36"
DIRECTIONS = ("full", "protected", "sham")


def style(axis, label):
    axis.set_title(label, color=INK, fontsize=13.7, fontweight="bold", loc="left", pad=11)
    axis.tick_params(length=0, labelcolor=INK, pad=5)
    axis.set_axisbelow(True)
    axis.grid(True, axis="y", color=GRID)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(payload, output):
    scopes = payload["geometry_by_condition"]
    series = [scopes[f"{seed}-top4-{route}"]["geometry"]
              for seed in (731201, 731211, 731221) for route in ("odd", "silu")]
    residual = np.array([row["norm_retained_after_projection"]**2 for row in series])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.9, 5.05), facecolor="white")
    figure.subplots_adjust(left=.09, right=.97, bottom=.20, top=.70, wspace=.29)
    figure.text(.045, .938, "Most initial answer-gradient energy is shared with removed views",
                color=INK, fontsize=19.5, fontweight="bold")
    figure.text(.045, .868, "Natural Questions · 16 basis articles · six fixed seed–route conditions",
                color=SUBTLE, fontsize=11)
    style(left, "A  Project out the removed-view gradients")
    x = np.arange(6)
    left.bar(x, 1-residual, color=SHARED, width=.67, label="Removed-view span")
    left.bar(x, residual, bottom=1-residual, color=SURVIVE, width=.67, label="Orthogonal remainder")
    left.set_ylim(0, 1.02)
    left.set_xticks(x, ["Odd", "SiLU"] * 3)
    left.set_xlabel("Route within each fixed seed pair", color=SUBTLE, labelpad=8)
    left.set_ylabel("Fraction of initial gradient energy", color=SUBTLE, labelpad=7)
    left.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))

    style(right, "B  Match the initial objective slope")
    for arm, color, label, symbol in (("full", SHARED, "Full gradient", "s"),
                                       ("protected", SURVIVE, "Protected", "o"),
                                       ("sham", SHAM, "Angular sham", "^")):
        x = [row["present_relative_ideal_decrease"][arm] for row in series]
        y = [row["removed_normalized_slope_max_absolute"][arm] for row in series]
        right.scatter(x, y, color=color, marker=symbol, s=41, alpha=.82, label=label, clip_on=False)
    right.set_xlim(.23, 1.06)
    right.set_ylim(-.021, .72)
    right.axhline(0, color="#74889f", linewidth=.85)
    right.set_xlabel("Present slope relative to the full gradient", color=SUBTLE, labelpad=8)
    right.set_ylabel("Largest normalized removed-view slope", color=SUBTLE, labelpad=8)
    for axis, anchor in ((left, .09), (right, .575)):
        handles, labels = axis.get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(anchor, .819),
                      frameon=False, fontsize=9, labelcolor=INK, ncol=len(labels), borderaxespad=0)

    figure.text(.045, .071, "Protected and sham steps have the same training-objective alignment. "
                "These local slopes use the basis articles before any finite edit.", color=SUBTLE, fontsize=8.9)
    figure.savefig(output.with_suffix(".png"), dpi=178, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                        "Title": "Natural Questions protected gradient geometry"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("aggregate", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.aggregate.read_bytes()
    if sha256(raw).hexdigest() != GRADE:
        raise ValueError("figure requires the exact committed native basis aggregate")
    plot(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
