"""Make the exact Natural Questions edit-dose and readout-curve figure."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


GRADE = "69011890f908983289177a16a1b0c7b1975b966f881ce2289baafe8c3c8502ae"
INK, SUBTLE = "#1e2a3a", "#536479"
WITNESS, EDITORIAL, GOLD, NORMALIZER = "#00766c", "#587aa2", "#774e92", "#ae551b"
LABELS = ("1/256", "1/128", "1/32", "1/8", "1/4", "1/2", "1")


def curve(bank, ages, field):
    return np.array([bank[str(age)]["odd"][field]["mean"] for age in ages], dtype=float)


def format_axis(axis, ticks, title, ylabel, limits):
    axis.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=14, pad=12)
    axis.set_xlim(-8.3, .3)
    axis.set_ylim(*limits)
    axis.set_xticks(ticks, LABELS)
    axis.set_xlabel("Relative edit size (log scale)", color=SUBTLE, labelpad=7)
    axis.set_ylabel(ylabel, color=SUBTLE, labelpad=8)
    axis.tick_params(length=0, pad=5, labelcolor=INK)
    axis.grid(True, which="major", color="#e4ebef", linewidth=.85)
    axis.set_axisbelow(True)
    axis.axhline(0, linewidth=1.1, color="#74889f")
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(data, output):
    values = data["analysis"]
    ages = values["ticks"][1:]
    pairs = values["full_minus_span"]
    x = np.log2(np.array(ages, dtype=float) / values["tick_denominator"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.9, 5.0), facecolor="white")
    figure.subplots_adjust(left=.088, right=.973, bottom=.19, top=.69, wspace=.33)
    figure.text(.045, .923, "A local prediction breaks down as the write grows",
                color=INK, fontsize=21, fontweight="bold")
    figure.text(.045, .855, "Natural Questions · full answer-informed write minus the write restricted to the adapter span",
                color=SUBTLE, fontsize=11)

    remainder = "likelihood_minus_vjp_per_unit_t"
    format_axis(left, x, "A  Difference from the stock derivative", "Nats per target token per unit dose", (-1.57, .58))
    for bank, color, offset, label in (("W", WITNESS, -.06, "Annotated witness"),
                                        ("C", EDITORIAL, .06, "Editorial control")):
        points = curve(pairs[bank], ages, remainder)
        intervals = np.array([pairs[bank][str(age)]["odd"][remainder]["paired_pointwise_ci95"] for age in ages]).T
        left.errorbar(x+offset, points, yerr=[points-intervals[0], intervals[1]-points], color=color, marker="o",
                      markersize=5, linewidth=1.45, capsize=3, label=label)
    format_axis(right, x, "B  Witness score components", "Nats or logit units / token / unit dose", (-.36, 1.84))
    witness = pairs["W"]
    for field, sign, color, label in (("gold_logit_per_unit_t", 1, GOLD, "Correct answer logit"),
                                      ("logsumexp_per_unit_t", -1, NORMALIZER, "Minus log normalization"),
                                      ("likelihood_per_unit_t", 1, WITNESS, "Answer log probability")):
        right.plot(x, sign*curve(witness, ages, field), color=color, marker="o", markersize=5, linewidth=1.8, label=label)
    for axis, anchor, columns in ((left, .088, 2), (right, .568, 3)):
        artists, labels = axis.get_legend_handles_labels()
        figure.legend(artists, labels, loc="upper left", bbox_to_anchor=(anchor, .823), frameon=False, fontsize=8.5,
                      labelcolor=INK, ncol=columns, handlelength=1.2, columnspacing=1.08, borderaxespad=0)

    figure.text(.045, .066, "16 development articles and three fixed fits. Panel A uses paired pointwise 95% intervals. "
                "Panel B shows component means.", color=SUBTLE, fontsize=9.2)
    figure.savefig(output.with_suffix(".png"), dpi=178, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                        "Title": "Natural Questions write-dose geometry"})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("grade", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    payload = args.grade.read_bytes()
    if sha256(payload).hexdigest() != GRADE:
        raise ValueError("this figure requires the exact independent grade")
    plot(json.loads(payload), args.output)


if __name__ == "__main__":
    main()
