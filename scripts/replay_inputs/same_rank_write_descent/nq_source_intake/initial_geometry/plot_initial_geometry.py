"""Plot the exact initial native write-gradient spectrum and overlap controls."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


SAFE = "4be30b960d83bc30197b389349e158cef896012a14390832507e7a09bb10571f"
INK, SUBTLE, GRID = "#1e2a3a", "#536479", "#e4ebef"
ODD, SILU, MARGINAL, SHUFFLED = "#00766c", "#884da1", "#476f95", "#b26534"
RANKS = (1, 4, 8, 16, 32, 64)


def style(axis, title):
    axis.set_title(title, color=INK, fontsize=14, fontweight="bold", loc="left", pad=11)
    axis.tick_params(length=0, pad=6, labelcolor=INK)
    axis.set_axisbelow(True)
    axis.grid(True, color=GRID)
    axis.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(payload, output):
    scopes = payload["scopes"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.9, 5.05), facecolor="white")
    figure.subplots_adjust(left=.09, right=.975, bottom=.19, top=.69, wspace=.30)
    figure.text(.045, .934, "Different write spaces preserve nearly the same initial gradient",
                color=INK, fontsize=20, fontweight="bold")
    figure.text(.045, .865, "Natural Questions · 16 basis-design articles · three paired seeds with odd and SiLU routes",
                color=SUBTLE, fontsize=11)
    style(left, "A  Most gradient energy is in one direction")
    x = np.arange(len(RANKS), dtype=float)
    for route, color, marker, offset, label in (
            ("odd", ODD, "o", -.027, "Top-four odd"), ("silu", SILU, "x", .027, "Top-four SiLU")):
        selected = [value for key, value in scopes.items() if key.endswith(route)]
        for i, row in enumerate(selected):
            series = row["paired_complement_singular_energy_cumulative"]
            left.plot(x+offset, [series[str(rank)] for rank in RANKS], color=color, marker=marker,
                      markersize=4.5, linewidth=1.05, alpha=.83, label=label if i == 0 else None)
    left.set_ylim(.883, 1.008)
    left.set_xticks(x, RANKS)
    left.set_xlabel("Largest singular directions included", color=SUBTLE, labelpad=8)
    left.set_ylabel("Cumulative squared singular energy", color=SUBTLE, labelpad=7)

    style(right, "B  Large mean angle, high captured energy")
    for basis, color, marker, label in (("marginal", MARGINAL, "s", "Marginal basis"),
                                         ("shuffled", SHUFFLED, "^", "Shuffled basis")):
        readings = [row["principal_angle_summaries_degrees"][f"paired_vs_{basis}"]["mean"] for row in scopes.values()]
        energy = [row["moment_energy_fractions"][basis]["paired_complement"] for row in scopes.values()]
        right.scatter(readings, energy, color=color, marker=marker, alpha=.83, label=label, s=38)
    right.set_xlim(38., 48.5)
    right.set_ylim(.89, 1.003)
    right.set_xlabel("Mean principal angle from paired span (degrees)", color=SUBTLE, labelpad=8)
    right.set_ylabel("Paired gradient energy captured", color=SUBTLE, labelpad=7)
    for axis, anchor in ((left, .09), (right, .586)):
        handles, labels = axis.get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(anchor, .813),
                      frameon=False, fontsize=9, labelcolor=INK, ncol=2, borderaxespad=0)

    figure.text(.045, .064, "The paired basis captures the complementary gradient by construction. The energy axis is zoomed in each panel. "
                "These are initial training measurements.", color=SUBTLE, fontsize=8.8)
    figure.savefig(output.with_suffix(".png"), dpi=178, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                        "Title": "Initial matched write-space geometry"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("aggregate", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.aggregate.read_bytes()
    if sha256(raw).hexdigest() != SAFE:
        raise ValueError("this figure requires the exact verified basis aggregate")
    plot(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
