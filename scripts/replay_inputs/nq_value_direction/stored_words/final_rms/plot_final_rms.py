"""Plot the independently graded Natural Questions terminal RMS decomposition."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


GRADE = "0173cbf2d970f62ec32d1e4fbc191a837edbdd6a34304fdecd50b81072242cc7"
INK, SUBTLE, GRID = "#1e2a3a", "#536479", "#e4ebef"
COMPONENTS = (
    ("gold_logit", "Observed gold logit", "#774e92", "o"),
    ("fixed_stock_denominator", "Pre-normalization readout", "#00766c", "s"),
    ("changing_denominator", "RMS scale change", "#ae551b", "D"),
)
LABELS = ("1/256", "1/8", "1/2", "1")


def format_axis(axis, title):
    axis.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=14, pad=11)
    axis.tick_params(length=0, pad=6, labelcolor=INK)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(payload, output):
    report = payload["analysis"]
    ticks = report["ticks"][1:]
    response = report["full_minus_span"]["W"]
    bend = report["W_full_minus_span_primary_bend"]
    x = np.log2(np.array(ticks, dtype=float) / report["tick_denominator"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.9, 5.05), facecolor="white",
                                         gridspec_kw={"width_ratios": [1.24, 1]})
    figure.subplots_adjust(left=.093, right=.970, bottom=.19, top=.705, wspace=.63)
    figure.text(.045, .933, "Where the correct-answer logit response bends",
                color=INK, fontsize=21, fontweight="bold")
    figure.text(.045, .866, "Natural Questions · full answer-informed evidence write minus its in-span counterpart",
                color=SUBTLE, fontsize=11)

    format_axis(left, "A  The response at four edit sizes")
    left.set_xlim(-8.35, .35)
    left.set_xticks(x, LABELS)
    left.set_xlabel("Relative edit size (log scale)", color=SUBTLE, labelpad=8)
    left.set_ylabel("Gold-logit units / token / unit edit", color=SUBTLE, labelpad=8)
    left.grid(True, color=GRID)
    left.axhline(0, color="#74889f", linewidth=1.05)
    for field, label, color, marker in COMPONENTS:
        points = [response[str(tick)]["by_component"][field]["mean"] for tick in ticks]
        left.plot(x, points, color=color, marker=marker, markersize=5, linewidth=1.7, label=label)

    format_axis(right, "B  Change from smallest to full edit")
    right.set_yticks(range(len(COMPONENTS)), [row[1] for row in COMPONENTS])
    right.set_ylim(len(COMPONENTS) - .55, -.55)
    right.set_xlabel("Change in response, same units", color=SUBTLE, labelpad=8)
    right.grid(True, axis="x", color=GRID)
    right.axvline(0, color="#74889f", linewidth=1.05)
    for i, (field, _, color, marker) in enumerate(COMPONENTS):
        item = bend[field]
        value, (lo, hi) = item["mean"], item["simultaneous_paired_ci95"]
        right.errorbar(value, i, xerr=[[value - lo], [hi - value]],
                       color=color, marker=marker, markersize=5, capsize=4, linewidth=1.55)

    traces, labels = left.get_legend_handles_labels()
    figure.legend(traces, labels, loc="upper left", bbox_to_anchor=(.093, .822), frameon=False, fontsize=9,
                  labelcolor=INK, ncol=3, handlelength=1.3, borderaxespad=0)
    figure.text(.045, .063, "Same 16 development articles and three fixed fits at every edit size. "
                "Panel B shows simultaneous paired 95% intervals.", color=SUBTLE, fontsize=9.1)
    figure.savefig(output.with_suffix(".png"), dpi=178, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                       "Title": "Natural Questions terminal normalization split"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("grade", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.grade.read_bytes()
    if sha256(raw).hexdigest() != GRADE:
        raise ValueError("this figure requires the exact independently sealed grade")
    plot(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
