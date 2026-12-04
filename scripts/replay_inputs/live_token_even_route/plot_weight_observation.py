"""Render native HotpotQA selection, evidence mass, and final-residual trajectories."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, ScalarFormatter

from reduce_weight_observation import AGES, COHORTS, SEEDS, STUDY


INK = "#182833"
MUTED = "#52636c"
GRID = "#dfe7ea"
IDENTITY = "#7b858c"
GROUP_STYLE = {"linked": ("#005887", "o"), "unlinked": ("#a34418", "s")}
AGE_POSITIONS = list(map(int, AGES))


def measure(data, key, cohort):
    return [data["arms"]["top4-silu"][age][cohort][key] for age in AGES]


def format_axes(axis, title, ylabel, *, note=None):
    axis.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=11.8, pad=17 if note else 9)
    if note:
        axis.text(0, 1.025, note, transform=axis.transAxes, fontsize=8.3, color=MUTED, va="bottom")
    axis.set_ylabel(ylabel, color=INK, fontsize=9.3, labelpad=9)
    axis.set_xlim(53, 267)
    axis.set_xticks(AGE_POSITIONS)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED, labelsize=9, pad=4)
    axis.grid(axis="y", linewidth=.8, color=GRID)
    axis.set_axisbelow(True)


def trajectory(axis, data, key, *, primary=True, scale=1.):
    bounds = []
    for idx, (cohort, (color, marker)) in enumerate(GROUP_STYLE.items()):
        points = measure(data, key, cohort)
        x = [age + (-1 if idx == 0 else 1) * (2.2 if primary else 4.3) for age in AGE_POSITIONS]
        center = [point["mean"] * scale if point["mean"] is not None else math.nan for point in points]
        low = [point["min"] * scale if point["min"] is not None else math.nan for point in points]
        high = [point["max"] * scale if point["max"] is not None else math.nan for point in points]
        error = ([mid - bottom for mid, bottom in zip(center, low, strict=True)],
                 [top - mid for top, mid in zip(high, center, strict=True)])
        axis.errorbar(x, center, yerr=error, color=color, alpha=.93 if primary else .55,
                      marker=marker, markersize=4.4 if primary else 3.0,
                      markerfacecolor=color if primary else "white", linewidth=1.65 if primary else 1.12,
                      elinewidth=.9, capsize=2.1, linestyle="-" if primary else "--")
        bounds.extend(value for value in (*low, *high) if math.isfinite(value))
    return bounds


def zero_axis(axis, values):
    high = max(values, default=0.)
    axis.set_ylim(0, high * 1.14 if high else .01)
    axis.axhline(0, color=IDENTITY, linewidth=1.2, linestyle=":", zorder=3, clip_on=False)


def render(data, prefix):
    if (data["study"] != STUDY or tuple(data["seeds"]) != SEEDS or data["source_questions"] != COHORTS
            or data["ages"] != AGE_POSITIONS or data["linear_identity_exact"] is not True):
        raise ValueError("unexpected HotpotQA weight trajectory or missing exact linear identity")
    paths = (prefix.with_suffix(".png"), prefix.with_suffix(".pdf"))
    if any(path.exists() for path in paths):
        raise FileExistsError("weight trajectory figure already exists")
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(9.2, 6.35), facecolor="white")
        fig.subplots_adjust(left=.112, right=.961, bottom=.20, top=.77, wspace=.30, hspace=.57)
        fig.text(.105, .943, "What changes when retrieval keeps the same keys?", fontsize=17.1,
                 fontweight="bold", color=INK, va="top")
        fig.text(.105, .894, "Final HotpotQA query after removing the SiLU even component · 192 questions, both answer orders",
                 fontsize=9.4, color=MUTED, va="top")
        handles = [Line2D([], [], marker=marker, color=color, label=cohort.capitalize(), linewidth=1.6, markersize=4.2)
                   for cohort, (color, marker) in GROUP_STYLE.items()]
        handles.append(Line2D([], [], color=IDENTITY, linestyle=":", label="Linear identity, where applicable"))
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.101, .848),
                   ncols=3, frameon=False, handlelength=2.25, columnspacing=1.7, labelcolor=MUTED, fontsize=8.8)

        format_axes(a, "A  Shortlist stability", "Unchanged head views", note="Zoomed percentage scale")
        values = trajectory(a, data, "stable_support_fraction")
        low = min(values, default=1.)
        margin = max(.007, (1. - low) * .21)
        lower = max(0., low - margin)
        a.set_ylim(lower, 1. + margin * .42)
        ticks = [tick for tick in a.get_yticks() if lower <= tick < 1. - max(.002, (1. - lower) * .12)]
        a.set_yticks([*ticks, 1.])
        a.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=1))
        a.axhline(1., color=IDENTITY, linestyle=":", linewidth=1.1)

        format_axes(b, "B  Gold evidence on the shortlist", "Share of all head views", note="Edited (solid) · Stock (dashed)")
        values = trajectory(b, data, "gold_stock_available_fraction", primary=False)
        values.extend(trajectory(b, data, "gold_edited_available_fraction"))
        b.set_ylim(0., min(1.03, max(.08, max(values, default=0.) * 1.14)))
        b.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))

        format_axes(c, "C  Gold mass shift on stable heads", "Mean absolute shift (pp)", note="Includes heads with zero gold mass")
        zero_axis(c, trajectory(c, data, "gold_abs_mass_shift_stable", scale=100.))

        format_axes(d, "D  Change in the final residual", "Mean L₂ displacement", note="All views (solid) · All four heads stable (dashed)")
        values = trajectory(d, data, "residual_l2_all_heads_stable", primary=False)
        values.extend(trajectory(d, data, "residual_l2_all"))
        zero_axis(d, values)
        residual_format = ScalarFormatter(useMathText=True)
        residual_format.set_powerlimits((-2, 3))
        d.yaxis.set_major_formatter(residual_format)
        d.yaxis.get_offset_text().set_color(MUTED)
        for axis in (c, d):
            axis.set_xlabel("Training update", color=MUTED, fontsize=9.3, labelpad=7)

        fig.text(.105, .095, "Points average the three fixed fits. Whiskers show the fit minimum and maximum.",
                 color=MUTED, fontsize=9.0)
        fig.text(.105, .058, "Mass and residual magnitudes average the available answer orders within each question first.",
                 color=MUTED, fontsize=9.0)
        try:
            fig.savefig(paths[0], dpi=250, metadata={"Software": "KAM scientific figures"})
            fig.savefig(paths[1], metadata={"Creator": "KAM scientific figures", "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    render(json.loads(args.input.read_text()), args.output_prefix)


if __name__ == "__main__":
    main()
