"""Draw an exact point-cloud counterexample using only its closed-form counts."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, PercentFormatter
import numpy as np


INK, MUTED, GRID = "#132f3e", "#46606b", "#dce6ec"
CLUSTER, PROBE = "#087460", "#ad5709"


def relative_error(n):
    """RMS distance error divided by late RMS distance for 2*n+1 labels."""
    return 1 / np.sqrt(8 * np.asarray(n, dtype=np.float64) + 4)


def shared_neighbors(n):
    """Lower bound when a within-cluster neighbor list fits inside each cluster."""
    return 2 * n / (2 * n + 1)


def place_points(axis):
    for y, title, probe, components in ((1, "Before", 1, 2), (0, "After", 2, 3)):
        axis.hlines(y, 0, 4, color=GRID, linewidth=1.2, linestyles="dotted", zorder=1)
        if probe == 1:
            axis.hlines(y, 0, probe, color=CLUSTER, linewidth=4.1, zorder=2)
        for coordinate in (0, 4):
            axis.scatter(coordinate, y, s=115, facecolors="white", edgecolors=CLUSTER, linewidths=2.0, zorder=3)
            axis.scatter(coordinate, y, s=24, color=CLUSTER, zorder=4)
        axis.scatter(probe, y, s=79, color=PROBE, marker="D", edgecolors="white", linewidths=1.0, zorder=5)
        axis.text(-.21, y, title, ha="right", va="center", color=INK, fontsize=10, weight="bold")
        axis.text(4.23, y, f"{components} components", va="center", color=MUTED, fontsize=9)
    axis.text(0, 1.24, "n families", ha="center", color=CLUSTER, fontsize=9)
    axis.text(1, 1.24, "one family", ha="center", color=PROBE, fontsize=9)
    axis.text(4, 1.24, "n families", ha="center", color=CLUSTER, fontsize=9)
    axis.set(xlim=(-.9, 5.3), ylim=(-.33, 1.5), xticks=[0, 1, 2, 4], yticks=[], xlabel="Coordinate on the line")
    axis.spines[["left", "right", "top"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="x", length=0, colors=MUTED, pad=5)
    axis.xaxis.label.set_color(MUTED)


def draw_error(axis):
    size = np.geomspace(10, 10_000, 160)
    axis.plot(size, relative_error(size), color=CLUSTER, linewidth=2.4)
    example = 1000
    percent = relative_error(example)
    axis.scatter(example, percent, color=PROBE, s=57, marker="D", edgecolors="white", linewidths=1.0, zorder=3)
    axis.annotate(f"{percent:.2%} relative RMS error\n≥{shared_neighbors(example):.2%} average neighbor overlap",
                  (example, percent), (150, .0505), color=INK, fontsize=9.1, ha="left", va="bottom",
                  arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": .9})
    axis.set(xscale="log", xlim=(10, 10_000), ylim=(0, .12), xlabel="Families in each fixed cluster")
    axis.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    axis.yaxis.set_ticks(np.arange(0., .121, .03))
    axis.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
    axis.grid(axis="y", color=GRID, linewidth=.7, zorder=0)
    axis.spines[["left", "right", "top"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, colors=MUTED, pad=5)
    axis.xaxis.label.set_color(MUTED)


def render(output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.4, "figure.facecolor": "white", "text.color": INK}):
        figure, (left, right) = plt.subplots(1, 2, figsize=(11.9, 4.15), gridspec_kw={"width_ratios": (1.38, 1)})
        figure.subplots_adjust(left=.067, right=.967, bottom=.18, top=.74, wspace=.23)
        figure.text(.064, .93, "Stable average distances can hide a change in connectivity", fontsize=17, weight="bold")
        figure.text(.064, .864, "Exact point-cloud example", color=MUTED, fontsize=10.4)
        left.set_title("Connect points within distance 1.5", loc="left", fontsize=11.2, weight="bold", pad=14)
        right.set_title("Relative RMS distance error", loc="left", fontsize=11.2, weight="bold", pad=14)
        place_points(left)
        draw_error(right)
        saved_time = datetime(2026, 12, 4, tzinfo=timezone.utc)
        figure.savefig(output.with_suffix(".png"), dpi=280, facecolor="white", metadata={"Description": "Exact mathematical example"})
        figure.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM research", "CreationDate": saved_time,
                                                             "ModDate": saved_time})
        plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    render(cli.parse_args().output)


if __name__ == "__main__":
    main()
