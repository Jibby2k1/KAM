"""Render the exact sealed generated value-basis trajectories as a journal figure."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FuncFormatter


AGGREGATE_SHA = "dcd4b797cb1a42a2630d36f22d54e9943e0c5ffb32cfac53e760bf8a21075fd3"
PROTOCOL_SHA = "40d040fc9c531a14157af6a25b8197e1ba726726fbfb083f82f3e6dda446b9f3"
FIT_SHA = "8559ab794327d6d7fec6b971543d85877671ef2d7348e0bdce8597357869cd0f"
SEEDS = tuple(range(731601, 731613))
AGES = (0, 1, 2, 4, 8, 16)
VIEWS = {"same_pairing": "Same read pairing", "rotated_reads": "Reads rotated 90°"}
ARMS = {
    "paired_moment": ("Paired cross-moment", "#17658D", "o", "-", 2.5),
    "random_complement": ("Random complement", "#A45120", "s", "--", 1.95),
    "marginal": ("Marginal covariance", "#6E567D", "D", ":", 2.0),
    "in_span": ("Parent span", "#465966", "o", "-.", 1.4),
}
INK, MUTED, GRID = "#1B2834", "#465762", "#E5EAED"
DPI = 220
SIZE = (10.8, 5.9)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def pairs(values, reason):
    require(type(values) is list and len(values) == 2 and all(math.isfinite(x) for x in values)
            and values[0] <= values[1], reason)
    return values


def read_aggregate(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == AGGREGATE_SHA, "source is not the registered held aggregate")
    source = json.loads(raw)
    require(source["study"] == "kam-generated-rank-two-value-bases-v1"
            and source["phase"] == "complete_generated_held" and source["fit_seal_sha256"] == FIT_SHA
            and source["authority"]["protocol_sha256"] == PROTOCOL_SHA
            and tuple(source["fixed_fit_seeds"]) == SEEDS and source["held_families_per_fit"] == 128
            and source["two_views_share_each_held_family"] is True
            and source["held_gradients_used_for_fit"] is False, "held source, fit locks or denominators differ")
    analysis = source["analysis"]
    require(analysis["units"] == "reduction in mean half squared residual error per row"
            and analysis["bootstrap"]["unit"] == "whole held family within each fixed fit"
            and analysis["bootstrap"]["draws"] == 10000 and set(analysis["age_held"]) == set(VIEWS),
            "declared metric, bootstrap, or views differ")
    curves, comparisons = {}, {}
    for view in VIEWS:
        panel = analysis["age_held"][view]
        require(set(panel) == set(ARMS), "arm inventory changed")
        curves[view] = {}
        for arm, values in panel.items():
            require(tuple(item["age"] for item in values) == AGES, "checkpoint ages changed")
            means = tuple(item["mean_benefit"] for item in values)
            require(means[0] == 0. and all(math.isfinite(y) and abs(y) < .06 for y in means),
                    "benefits do not fit the common axis or starting definition")
            for row in values:
                pairs(row["paired_pointwise_ci95"], "invalid held trajectory uncertainty")
            curves[view][arm] = means
        prefix = "same" if view == "same_pairing" else "rotated"
        terminal = analysis["terminal_primary"][f"{prefix}_paired_minus_marginal"]
        lower, upper = pairs(terminal["paired_simultaneous_ci95"], "invalid terminal contrast interval")
        mean = terminal["mean"]
        curve_gap = curves[view]["paired_moment"][-1] - curves[view]["marginal"][-1]
        require(lower <= mean <= upper and math.isclose(mean, curve_gap, abs_tol=1e-12, rel_tol=1e-12)
                and (lower > 0. if view == "same_pairing" else upper < 0.),
                "terminal contrast does not match the plotted means and signed interpretation")
        comparisons[view] = (mean, lower, upper)
    return curves, comparisons


def signed(value):
    return f"{value:+.4f}".replace("-", "−")


def plot(source, destination):
    curves, comparisons = read_aggregate(source)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42,
                         "figure.dpi": DPI, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=SIZE)
    fig.subplots_adjust(left=.117, right=.959, top=.694, bottom=.256, wspace=.156)
    fig.text(.117, .938, "Paired updates help matched reads and hurt rotated reads", fontsize=19.0, weight="bold", va="top")
    fig.text(.117, .867, "Generated holdout  ·  128 paired families per fit  ·  12 fixed rank-two fits", fontsize=10.0,
             color=MUTED, va="top")

    handles = [Line2D([0], [0], color=c, marker=m, linestyle=ls, lw=lw, markersize=5,
                      markerfacecolor=c if key in ("paired_moment", "random_complement") else "white",
                      label=label)
               for key, (label, c, m, ls, lw) in ARMS.items()]
    fig.legend(handles=handles, ncols=4, loc="lower left", bbox_to_anchor=(.109, .768), frameon=False,
               fontsize=8.9, handlelength=2.4, columnspacing=1.4, handletextpad=.6)

    for ax, (view, title) in zip(axes, VIEWS.items(), strict=True):
        ax.set_title(title, loc="left", fontsize=11.6, fontweight="bold", pad=7)
        ax.set_xlim(-.28, 16.35)
        ax.set_ylim(-.0605, .0605)
        ax.set_xticks(AGES)
        ax.yaxis.set_major_locator(MultipleLocator(.02))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < .001 else f"{x:.2f}".replace("-", "−")))
        ax.tick_params(axis="both", labelsize=9, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.axhline(0, color="#B0BEC5", lw=1.05, zorder=1)
        for key in ("in_span", "marginal", "random_complement", "paired_moment"):
            _, color, mark, line, lw = ARMS[key]
            solid = key in ("paired_moment", "random_complement")
            # The near-zero controls retain actual y values. Alternate
            # symbols where the trajectories visibly coincide.
            markers = None if solid else [0, 2, 4] if key == "in_span" else [1, 3, 5]
            ax.plot(AGES, curves[view][key], color=color, linestyle=line, lw=lw, marker=mark, markersize=4.5,
                    markerfacecolor=color if solid else "white", markeredgewidth=.9, markevery=markers,
                    zorder=4 if solid else 3)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#AFBAC1")
        ax.set_xlabel("Optimizer updates", fontsize=9.2, labelpad=7)
        mean, low, high = comparisons[view]
        box_y = .109
        x = ax.get_position().x0
        fig.text(x, box_y + .043, "Step 16 · paired moment minus marginal", fontsize=8.7, color=MUTED)
        fig.text(x, box_y + .007, f"{signed(mean)}   [{signed(low)}, {signed(high)}]", fontsize=11.4,
                 color=ARMS["paired_moment"][1], weight="bold")
    axes[0].set_ylabel("Held loss reduction vs. step 0", fontsize=10.3, labelpad=10)
    fig.text(.117, .053, "Loss is mean half squared error per row. Positive values indicate lower held loss.",
             fontsize=8.1, color=MUTED)
    fig.text(.117, .026, "Parent span and marginal curves overlap near zero. Step-16 intervals are simultaneous 95% paired intervals over held families.",
             fontsize=8.1, color=MUTED)

    pdf_date = datetime(2026, 12, 4, tzinfo=timezone.utc)
    title = "Held value-basis training trajectories with fixed and rotated reads"
    fig.savefig(destination.with_suffix(".png"), dpi=DPI, metadata={"Title": title, "Software": "KAM research figure"})
    fig.savefig(destination.with_suffix(".pdf"), metadata={"Title": title, "Author": "KAM research",
                "Subject": "Generated held families and common-start rank-two fits", "CreationDate": pdf_date,
                "ModDate": pdf_date, "Creator": "KAM research figure"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    plot(args.aggregate, args.output_stem)
