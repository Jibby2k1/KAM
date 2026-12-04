"""Render the calibrated WikiSQL donor effects from the frozen public-safe grade."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


RECEIPT_SHA256 = "e0c79b7f103dc925e50a38bd1c73cb804453a50c840d7900056e7875c7d94d4a"
STUDY = "kam-wikisql-development-fixed-route-calibrated-effect-owner-grade-v1"
SEEDS = (731201, 731211, 731221)
DIRECTIONS = (("factual_to_changed", "Factual to changed"), ("changed_to_factual", "Changed to factual"))
MARGIN_MINIMUM, SWITCH_MINIMUM = .20, .10
INK, MUTED, GRID = "#1b2933", "#526573", "#e2e9ed"
JOINT, DIRECTION, THRESHOLD = "#006660", "#43618c", "#9d4519"


def interval(row, interval_key):
    mean = row["mean"]
    low, high = row[interval_key]
    fits = row["mean_by_seed"]
    if (set(fits) != set(map(str, SEEDS)) or not all(map(isfinite, (low, mean, high, *fits.values())))
            or not low <= mean <= high or not isclose(mean, sum(fits.values()) / len(SEEDS), abs_tol=1e-13)):
        raise ValueError("The paired interval or fixed-fit effects are invalid")
    return low, mean, high


def load(path):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != RECEIPT_SHA256:
        raise ValueError("The safe grade does not match its committed bytes")
    receipt = json.loads(payload)
    counts, decision = receipt["counts"], receipt["decision"]
    if (receipt["study"] != STUDY or receipt["scope"] != "original development families only"
            or receipt["nominee"] != "9-16" or receipt["held_input_opened"] is not False
            or receipt["answer_orientation_opened_after_exact_three_fit_dose_replay"] is not True
            or receipt["fidelity"]["passed"] is not True
            or decision["evaluated"] is not True or decision["advances"] is not False
            or decision["status"] != "misses_registered_threshold"
            or counts["families"] != 48 or counts["eligible_families"] != 48
            or counts["stock_competent_eligible_families"] != 31 or tuple(counts["fixed_seeds"]) != SEEDS
            or receipt["bootstrap"]["simultaneous_family"] != ["joint_adjusted_margin", *(key for key, _ in DIRECTIONS)]):
        raise ValueError("The frozen decision, eligibility or resampling scope disagrees")

    margins = [interval(receipt["margin"]["joint"]["adjusted"], "simultaneous_95_interval")]
    switches = []
    denominator = counts["stock_competent_eligible_families"] * len(SEEDS)
    for key, _ in DIRECTIONS:
        margins.append(interval(receipt["margin"][key]["adjusted"], "pointwise_95_interval"))
        direction = receipt["switch"][key]
        switches.append(interval(direction["adjusted"], "simultaneous_95_interval"))
        for arm in ("true", "sham"):
            results = direction[arm]
            if (results["families"] != 31 or results["fit_family_presentations"] != denominator
                    or results["count"] != 0 or results["rate"] != 0
                    or results["count_by_seed"] != dict.fromkeys(map(str, SEEDS), 0)):
                raise ValueError("Strict switches do not match the stock-competent denominator")
    if not 0 < margins[0][0] <= margins[0][2] < MARGIN_MINIMUM or any(switch != (0, 0, 0) for switch in switches):
        raise ValueError("The receipt does not support the figure's conclusions")
    return margins, switches, denominator


def configure_axis(axis, title, xlabel, labels, limits, ticks, threshold):
    axis.set_title(title, loc="left", color=INK, fontsize=11.8, fontweight="bold", pad=8)
    axis.set(xlim=limits, ylim=(len(labels) - .45, -.55), xlabel=xlabel)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xticks(ticks)
    axis.tick_params(axis="both", length=0, labelsize=9.1, pad=6, colors=MUTED)
    axis.xaxis.label.set_color(INK)
    axis.xaxis.labelpad = 8
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.75)
    axis.spines[:].set_visible(False)
    axis.axvline(0, color=MUTED, linewidth=.9)
    axis.axvline(threshold, color=THRESHOLD, linewidth=1.25, linestyle=(0, (4, 3)))


def number(value, decimals):
    if value == 0:
        return f"{0:.{decimals}f}"
    return f"{value:+.{decimals}f}".replace("-", "−")


def draw_interval(axis, row, values, *, color, marker, annotation_x, decimals, weight="normal"):
    low, center, high = values
    axis.errorbar(center, row, xerr=[[center - low], [high - center]], fmt=marker, color=color,
                  markerfacecolor="white" if low == high else color, markeredgewidth=1.4,
                  elinewidth=1.5, markersize=5.1, capsize=3, zorder=5)
    estimate, lower, upper = (number(value, decimals) for value in (center, low, high))
    axis.text(annotation_x, row, f"{estimate} [{lower}, {upper}]", color=color, va="center",
              fontsize=9.1, fontweight=weight)


def plot(margins, switches, denominator, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (margin, switch) = plt.subplots(2, 1, figsize=(8.2, 5.7), facecolor="white",
                                            gridspec_kw={"height_ratios": [1.12, .88]})
        fig.subplots_adjust(left=.242, right=.95, bottom=.234, top=.755, hspace=.66)
        title = "Calibrated donor swap misses the answer gates"
        fig.text(.06, .957, title, fontsize=17, fontweight="bold", va="top", color=INK)
        fig.text(.06, .906, "WikiSQL development · 48 families · fixed recipient query/key tensors · blocks 9–16",
                 fontsize=10, color=MUTED, va="top")
        fig.legend(handles=[Line2D([], [], color=MUTED, linewidth=.9, label="No adjusted gain"),
                            Line2D([], [], color=THRESHOLD, linewidth=1.25, linestyle=(0, (4, 3)),
                                   label="Decision minimum")],
                   loc="upper left", bbox_to_anchor=(.06, .867), borderaxespad=0, ncol=2,
                   fontsize=9.1, frameon=False, labelcolor=INK)

        direction_labels = [label for _, label in DIRECTIONS]
        configure_axis(margin, "A   Adjusted donor margin", "True donor − directional control (logits)",
                       ["Joint", *direction_labels], (-.038, .331), (0, .05, .10, .15, .20), MARGIN_MINIMUM)
        margin.xaxis.set_major_formatter(FuncFormatter(lambda x, _: format(x, ".2f").replace("-", "−")))
        for row, values in enumerate(margins):
            color, marker, weight = (JOINT, "D", "bold") if row == 0 else (DIRECTION, "o", "normal")
            draw_interval(margin, row, values, color=color, marker=marker,
                          annotation_x=.215, decimals=3, weight=weight)

        configure_axis(switch, "B   Adjusted strict answer switches",
                       "True donor − directional control (percentage points)", direction_labels,
                       (-1.8, 16.5), (0, 2.5, 5, 7.5, 10), 100 * SWITCH_MINIMUM)
        for row, values in enumerate(switches):
            draw_interval(switch, row, tuple(100 * x for x in values), color=DIRECTION, marker="o",
                          annotation_x=10.8, decimals=1)

        notes = (
            "The +0.20-logit threshold applies to the joint margin. Directional margin intervals are pointwise.",
            "Joint margin and strict-switch intervals are simultaneous at 95% across the three contrasts.",
            f"Strict switches use 31 families correct in both worlds and both orders in all three fits. Each arm is 0/{denominator} per direction.",
            "All observed strict differences were zero, yielding zero-width empirical intervals.",
        )
        for y, note in zip((.125, .095, .065, .035), notes, strict=True):
            fig.text(.06, y, note, fontsize=8.25, color=MUTED)

        metadata = f"Calibrated WikiSQL donor effect safe receipt SHA-256 {RECEIPT_SHA256}"
        try:
            fig.savefig(output.with_suffix(".png"), dpi=300, facecolor="white", metadata={"Description": metadata})
            fig.savefig(output.with_suffix(".pdf"), facecolor="white",
                        metadata={"Title": title, "Subject": metadata, "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output filename prefix for PNG and PDF")
    args = parser.parse_args()
    plot(*load(args.receipt), args.output)


if __name__ == "__main__":
    main()
