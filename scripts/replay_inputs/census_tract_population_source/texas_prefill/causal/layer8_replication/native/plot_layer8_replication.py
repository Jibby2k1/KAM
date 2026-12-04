"""Plot the independent Texas replication and the earlier descriptive position pattern."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


REPLICATION = "260d5959a2806b6700519d75eb5544ef173ac5d75f0ccaf7f143d27b92b63895"
DISCOVERY = "af2004ca930cb3ab0d08b51c7d6f4ca29fb60f3f3a5fc7602d926eaeb6ab9b55"
INK, SUBTLE, GRID = "#1e2a3a", "#536479", "#e4ebef"
REPEAT, EARLIER = "#00766c", "#81a3bb"


def read_exact(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("both figure sources must be exact verified grades")
    return json.loads(raw)["analysis"]


def clean(axis, title):
    axis.set_title(title, color=INK, fontweight="bold", loc="left", fontsize=14, pad=12)
    axis.tick_params(length=0, pad=6, labelcolor=INK)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(native, earlier, output):
    primary = native["primary_intersection"]
    condition = primary["matched"]
    rows = primary["literal_switch"]["target"]["by_target_row"]
    prior = earlier["literal_complete_stock_county_pointwise"]["8"]["target_bidirectional_joint"]["by_target_row"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, facecolor="white", figsize=(12.9, 5.05),
                                         gridspec_kw={"width_ratios": [1, 1.05]})
    figure.subplots_adjust(left=.17, right=.974, bottom=.20, top=.69, wspace=.38)
    figure.text(.045, .934, "The early source-row effect survives dose matching",
                color=INK, fontsize=21, fontweight="bold")
    figure.text(.045, .865, "Frozen Llama · after decoder layer 8 · 24 new Texas counties",
                color=SUBTLE, fontsize=11)

    clean(left, "A  Equal-size edits on fresh counties")
    left.set_xlim(-.12, 2.)
    left.set_ylim(1.55, -.55)
    left.set_xlabel("Signed donor-answer margin change (logits)", color=SUBTLE, labelpad=9)
    left.set_yticks([0, 1], ["Target-row effect", "Target minus\nother changed row"])
    left.axvline(0, color="#74889f", linewidth=1.05)
    left.grid(True, axis="x", color=GRID)
    for row, field in enumerate(("matched_target", "matched_target_minus_changed_nontarget")):
        values = condition[field]
        value, (lo, hi) = values["estimate"], values["simultaneous_95_interval"]
        left.errorbar(value, row, xerr=[[value - lo], [hi - value]], color=REPEAT,
                      marker="o", markersize=5.5, linewidth=1.55, capsize=4)
        left.annotate(f"{value:+.2f} [{lo:.2f}, {hi:.2f}]", (value, row), xytext=(0, 12),
                      textcoords="offset points", ha="center", fontsize=9, color=REPEAT, fontweight="bold")

    clean(right, "B  The first printed row stays harder")
    position = np.arange(4, dtype=float)
    right.bar(position - .17, prior, width=.31, color=EARLIER, label="Discovery")
    right.bar(position + .17, rows, width=.31, color=REPEAT, label="Fresh replication")
    for i, value in enumerate(rows):
        right.text(position[i] + .17, value + .027, f"{value:.0%}", color=REPEAT,
                   fontweight="bold", ha="center", fontsize=8.8)
    right.set_xticks(position, ["1st", "2nd", "3rd", "4th"])
    right.set_ylim(0, 1)
    right.set_xlabel("Printed position of target row", color=SUBTLE, labelpad=9)
    right.set_ylabel("Pairs where both answers switch", color=SUBTLE, labelpad=8)
    right.grid(True, axis="y", color=GRID)
    right.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    traces, labels = right.get_legend_handles_labels()
    figure.legend(traces, labels, loc="upper left", bbox_to_anchor=(.63, .811),
                  frameon=False, fontsize=9, labelcolor=INK, ncol=2, borderaxespad=0)

    figure.text(.045, .066, "A shows simultaneous paired 95% intervals. B shows whole-row swaps on two disjoint cohorts. "
                "Other changed rows had zero two-way switches in both.", color=SUBTLE, fontsize=8.7)
    figure.savefig(output.with_suffix(".png"), dpi=178, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                        "Title": "Independent Texas layer 8 causal replication"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("replication_grade", type=Path)
    cli.add_argument("discovery_grade", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    plot(read_exact(args.replication_grade, REPLICATION), read_exact(args.discovery_grade, DISCOVERY), args.output)


if __name__ == "__main__":
    main()
