"""Plot the sealed fixed-reader study from its released aggregate."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


STUDY = "kam-nq-untouched-recipient-age-factorial-v1"
LOW, HIGH, CONTROL = "#275d9f", "#b74f19", "#3d7455"
INK, SOFT, HAIRLINE = "#23364d", "#4b5d71", "#dbe4e9"


def error_mark(ax, x, y, bounds, color, *, horizontal=False, marker="o"):
    # Percentile intervals need not contain the point estimate.
    if horizontal:
        ax.hlines(y, *bounds, color=color, lw=2.1, zorder=3)
        ax.scatter(x, y, color=color, marker=marker, s=53, zorder=4)
    else:
        ax.vlines(x, *bounds, color=color, lw=2.1, zorder=3)
        ax.scatter(x, y, color=color, marker=marker, s=53, zorder=4)


def style_axis(ax, direction):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(HAIRLINE)
    ax.tick_params(length=0, pad=8, labelcolor=INK)
    ax.grid(axis=direction, color=HAIRLINE, linewidth=.8)
    ax.set_axisbelow(True)


def figure(receipt):
    if (receipt["study"] != STUDY or receipt["held_role_opened"] is not False
            or receipt["individual_scores_exported"] is not False):
        raise ValueError("Expected the released development aggregate")
    analysis = receipt["analysis"]
    cells, primary = analysis["age_dose_pointwise"], analysis["primary"]
    controls = analysis["residual_baselines_pointwise"]
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK, "text.color": INK,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "axes.unicode_minus": True,
    }):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 5.0), gridspec_kw={"width_ratios": [1.0, 1.15]})
        fig.subplots_adjust(left=.095, right=.976, top=.70, bottom=.205, wspace=.58)
        fig.text(.095, .934, "Donor directions and sizes in one frozen reader", fontsize=21, weight="bold")
        fig.text(.095, .873, f"Natural Questions · {analysis['article_count']} physically admitted development articles · three fixed fits", color=SOFT)
        left.set_title("A   Same directions at both sizes", loc="left", weight="bold", pad=14)
        left.axhline(0, color=SOFT, linewidth=1, alpha=.65)
        for dose, color, marker, offset in (("low", LOW, "o", -.055), ("high", HIGH, "s", .055)):
            x = [offset, 1.0 + offset]
            estimates = [cells[age][dose]["specificity"] for age in ("64", "256")]
            points = [estimate["mean"] for estimate in estimates]
            left.plot(x, points, color=color, linewidth=1.5, zorder=2, label=f"{dose.title()} size")
            for position, point, estimate in zip(x, points, estimates, strict=True):
                error_mark(left, position, point, estimate["paired_pointwise_ci95"], color, marker=marker)
        left.set_xlim(-.23, 1.23)
        left.set_xticks([0, 1], ["Update 64", "Update 256"])
        left.set_ylabel("Evidence specificity\n(nats per answer token)")
        left.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.11), fontsize=9)
        left.yaxis.set_major_locator(MaxNLocator(nbins=5))
        style_axis(left, "y")

        right.set_title("B   Registered effects and a scale control", loc="left", weight="bold", pad=14)
        right.axvspan(-.05, .05, color="#f0f5fa", zorder=0)
        right.axvline(0, color=SOFT, linewidth=1, alpha=.68)
        rows = (("Direction", "angle"), ("Size", "norm"), ("Direction − size", "angle_minus_norm"),
                ("Late, larger edit", "late_high"))
        for index, (_, key) in enumerate(rows):
            estimate = primary[key]
            error_mark(right, estimate["mean"], index, estimate["paired_simultaneous_ci95"], LOW, horizontal=True)
        matched = controls["high"]["specificity"]
        error_mark(right, matched["mean"], 4, matched["paired_pointwise_ci95"], CONTROL, horizontal=True, marker="D")
        right.set_yticks(range(5), [label for label, _ in rows] + ["Matched residual"])
        right.invert_yaxis()
        right.set_xlabel("Change in evidence specificity")
        right.xaxis.set_major_locator(MaxNLocator(nbins=5))
        style_axis(right, "x")

        full = controls["full"]["specificity"]
        low, high = full["paired_pointwise_ci95"]
        fig.text(.095, .100, f"Full native residual specificity   {full['mean']:+.3f} [{low:+.3f}, {high:+.3f}] nats per answer token", color=CONTROL)
        fig.text(.095, .052, "95% paired intervals · Four registered effects use simultaneous intervals · All other intervals are pointwise", color=SOFT, fontsize=9)
        return fig


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("aggregate", type=Path)
    args.add_argument("output_prefix", type=Path)
    parsed = args.parse_args()
    with parsed.aggregate.open() as stream:
        aggregate = json.load(stream)
    fig = figure(aggregate)
    fig.savefig(parsed.output_prefix.with_suffix(".png"), dpi=185, metadata={"Software": "KAM research"})
    fig.savefig(parsed.output_prefix.with_suffix(".pdf"), metadata={"Creator": "KAM research", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
