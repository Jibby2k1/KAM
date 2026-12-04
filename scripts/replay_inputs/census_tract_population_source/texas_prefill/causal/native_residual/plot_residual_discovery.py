"""Plot the layer and source-position dependence of Texas literal row swaps."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


GRADE = "af2004ca930cb3ab0d08b51c7d6f4ca29fb60f3f3a5fc7602d926eaeb6ab9b55"
INK, SUBTLE, GRID = "#1e2a3a", "#536479", "#e4ebef"
TARGET, CONTROL = "#00766c", "#94623b"
LAYERS = ("8", "16", "24")
ROWS = ("1st", "2nd", "3rd", "4th")


def format_axis(axis, title):
    axis.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=14, pad=12)
    axis.tick_params(length=0, pad=6, labelcolor=INK)
    axis.grid(True, axis="y", color=GRID)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(payload, output):
    report = payload["analysis"]
    rows = report["literal_complete_stock_county_pointwise"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.9, 5.05), facecolor="white")
    figure.subplots_adjust(left=.09, right=.972, bottom=.20, top=.69, wspace=.28)
    figure.text(.045, .934, "A source-row swap moves answers at layer 8",
                color=INK, fontsize=21, fontweight="bold")
    figure.text(.045, .866, "Frozen Llama · literal donor swaps on 24 Texas discovery counties",
                color=SUBTLE, fontsize=11)

    format_axis(left, "A  Donor-label margin by layer")
    x = np.arange(len(LAYERS), dtype=float)
    left.set_xticks(x, LAYERS)
    left.set_ylim(-1.7, 28)
    left.set_xlabel("Swap point (after decoder layer)", color=SUBTLE, labelpad=8)
    left.set_ylabel("Signed donor-label contrast (logits)", color=SUBTLE, labelpad=7)
    left.axhline(0, color="#74889f", linewidth=1.1)
    for site, offset, color, label, marker in (
            ("target_logit", -.11, TARGET, "Target row", "o"),
            ("changed_nontarget_logit", .11, CONTROL, "Other changed row", "s")):
        values = np.array([rows[layer][site]["estimate"] for layer in LAYERS])
        lo, hi = np.array([rows[layer][site]["pointwise_95_interval"] for layer in LAYERS]).T
        left.errorbar(x + offset, values, yerr=[values - lo, hi - values],
                      color=color, marker=marker, markersize=5.2, linestyle="none", capsize=4, label=label)

    format_axis(right, "B  Both answers switch at layer 8")
    bars = rows["8"]["target_bidirectional_joint"]["by_target_row"]
    right.bar(ROWS, bars, color=TARGET, width=.60)
    for row, value in zip(ROWS, bars, strict=True):
        right.text(row, value + .032, f"{value:.1%}", ha="center", color=TARGET, fontweight="bold")
    right.set_ylim(0, 1)
    right.set_xlabel("Printed position of the target source row", color=SUBTLE, labelpad=8)
    right.set_ylabel("Share of pairs with two exact switches", color=SUBTLE, labelpad=8)
    right.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    traces, labels = left.get_legend_handles_labels()
    figure.legend(traces, labels, loc="upper left", bbox_to_anchor=(.09, .817),
                  frameon=False, fontsize=9, labelcolor=INK, ncol=2, borderaxespad=0)
    figure.text(.045, .069, "864 paired swaps and 216 per printed position. Other changed rows had zero two-way switches. "
                "Panel A shows paired pointwise 95% intervals.", color=SUBTLE, fontsize=8.9)
    figure.savefig(output.with_suffix(".png"), dpi=178, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                        "Title": "Texas native residual row swaps"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("grade", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.grade.read_bytes()
    if sha256(raw).hexdigest() != GRADE:
        raise ValueError("this figure requires the independently verified discovery grade")
    plot(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
