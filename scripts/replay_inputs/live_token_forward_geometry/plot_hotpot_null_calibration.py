"""Render the frozen HotpotQA development null receipt as vector PDF and PNG."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


PIN = "d6c2d25fea737ffd6cca11e252094cda2f18962e43e78652741e279b43deb4a9"
STUDY = "kam-hotpot-forward-development-same-article-null-calibration-v1"
PROTOCOL = "6efd50094ebd9c75ecd7c320f5c388aae6e7d436974a1189e5c9b97957f1b00d"
AGES = (64, 128, 192, 256)
ARMS = ("top4-linear", "top4-silu")
FITS = ("731201", "731211", "731221")
COHORTS = ("all", "linked", "unlinked")
RANK = "direct_gold_vs_null_auc"
GOLD = "gold_shortlist_hit_fraction"
NULL = "null_shortlist_hit_fraction"
MEAN = "paired_fits_mean"

INK, MUTED, GRID = "#172835", "#4f626e", "#e2e9ec"
EVIDENCE, CONTROL, RANK_COLOR = "#176982", "#a44f26", "#294f78"
ARM_STYLE = {
    "top4-linear": ("-", "o", "Linear"),
    "top4-silu": ((0, (3, 2)), "s", "SiLU"),
}


def require(check, message):
    if not check:
        raise ValueError(message)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def read(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "unexpected signed receipt bytes")
    report = json.loads(raw)
    require(report["study"] == STUDY and report["protocol_sha256"] == PROTOCOL
            and tuple(report["ages"]) == AGES and tuple(report["arms"]) == ARMS
            and set(report["fits"]) == set(FITS) and set(report["statistics"]) == set(COHORTS)
            and report["null_admitted_families"] == 138 and report["held_input_opened"] is False
            and report["new_inference_run"] is False and report["case_records_exported"] is False
            and report["independent_null_replicas_exact"] is True
            and report["bootstrap"]["interval"] == "pointwise 95% percentile"
            and report["bootstrap"]["draws"] == 20_000,
            "unexpected development scope or inference design")
    trajectories, effects, counts = {}, {}, {}
    for cohort in COHORTS:
        row = report["statistics"][cohort]
        counts[cohort] = row["families"]
        traces = row["trajectories"]
        require(set(traces) == {*FITS, MEAN}, "missing fixed-fit trajectories")
        trajectories[cohort] = {}
        for metric in (RANK, GOLD, NULL):
            curves = {}
            for arm in ARMS:
                curve = [traces[MEAN][arm][str(age)][metric] for age in AGES]
                require(all(finite(value) and 0 <= value <= 1 for value in curve), "invalid probability")
                for age, value in zip(AGES, curve, strict=True):
                    fit_values = [traces[fit][arm][str(age)][metric] for fit in FITS]
                    require(math.isclose(value, math.fsum(fit_values) / len(FITS), abs_tol=1e-12, rel_tol=0),
                            "trajectory differs from its fixed fits")
                curves[arm] = curve
            trajectories[cohort][metric] = curves
        endpoint = row["contrasts"]["endpoint_interaction"][MEAN][RANK]
        value = endpoint["mean"]
        bounds = endpoint["paired_family_95_interval"]
        require(len(bounds) == 2 and all(map(finite, (value, *bounds))) and bounds[0] <= value <= bounds[1],
                "invalid direct-rank interaction interval")
        linear, silu = (trajectories[cohort][RANK][arm] for arm in ARMS)
        require(math.isclose(value, (silu[-1] - silu[0]) - (linear[-1] - linear[0]), abs_tol=1e-12, rel_tol=0),
                "interaction does not match its endpoints")
        effects[cohort] = 100 * value, tuple(100 * bound for bound in bounds)
    require(counts == {"all": 138, "linked": 68, "unlinked": 70}, "unexpected matched family counts")
    return trajectories["all"], effects, counts


def section(ax, tag, title, note):
    ax.text(0, 1.18, f"{tag}  {title}", transform=ax.transAxes, color=INK, fontsize=13.1,
            fontweight="bold", va="top")
    ax.text(0, 1.083, note, transform=ax.transAxes, color=MUTED, fontsize=8.55, va="top")


def setup_trajectory(ax, low, high, yticks):
    ax.set(xlim=(50, 271), xticks=AGES, ylim=(low, high), yticks=yticks)
    ax.set_xlabel("Training update", color=MUTED, labelpad=7)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0 if low < 20 else 2))
    ax.grid(axis="y", color=GRID, linewidth=.75)
    ax.set_axisbelow(True)


def plot_curve(ax, curve, arm, color):
    linestyle, marker, _ = ARM_STYLE[arm]
    ax.plot(AGES, [100 * value for value in curve], color=color, linestyle=linestyle, marker=marker,
            markerfacecolor=color if marker == "o" else "white", markeredgecolor=color,
            linewidth=1.65, markersize=5.1, markeredgewidth=1.16, clip_on=False)


def render(data_path, output):
    curves, effects, counts = read(data_path)
    paths = (output.with_suffix(".png"), output.with_suffix(".pdf"))
    require(not any(path.exists() or path.is_symlink() for path in paths), "outputs must be new files")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.2, "pdf.fonttype": 42,
                         "axes.unicode_minus": True}):
        fig, (rank_ax, incidence_ax, effect_ax) = plt.subplots(
            1, 3, figsize=(12.15, 4.55), facecolor="white", gridspec_kw={"width_ratios": [1, 1, 1.12]},
        )
        fig.subplots_adjust(left=.066, right=.962, bottom=.238, top=.650, wspace=.54)
        fig.text(.065, .949, "HotpotQA evidence and a same-article null", color=INK, fontsize=20,
                 fontweight="bold", va="top")
        fig.text(.065, .886, "138 reused development families  •  Three fixed paired fits",
                 color=MUTED, fontsize=10.5, va="top")

        section(rank_ax, "A", "Direct pair ordering", "Evidence key outranks null key; ties count half")
        setup_trajectory(rank_ax, 49.43, 50.06, (49.50, 49.75, 50.00))
        rank_ax.axhline(50, linestyle=(0, (1.5, 2)), color=MUTED, linewidth=1)
        for arm in ARMS:
            plot_curve(rank_ax, curves[RANK][arm], arm, RANK_COLOR)

        section(incidence_ax, "B", "Actual top-four incidence", "Share of head reads containing a key from the span")
        setup_trajectory(incidence_ax, 8.15, 13.9, (9, 10, 11, 12, 13))
        for metric, color in ((GOLD, EVIDENCE), (NULL, CONTROL)):
            for arm in ARMS:
                plot_curve(incidence_ax, curves[metric][arm], arm, color)
        incidence_ax.legend(handles=[Line2D([], [], color=EVIDENCE, linewidth=2, label="Gold evidence"),
                                    Line2D([], [], color=CONTROL, linewidth=2, label="Same-article null")],
                            loc="upper right", frameon=False, fontsize=8.1, labelcolor=MUTED, borderpad=.1,
                            handlelength=1.6, labelspacing=.45)

        section(effect_ax, "C", "Endpoint interaction", "Direct AUC change, SiLU minus linear (64→256)")
        effect_ax.set(xlim=(-.119, .058), ylim=(-.5, 2.5), xticks=(-.10, -.05, 0, .05), yticks=(2, 1, 0),
                      yticklabels=[f"{name.title()} ({counts[name]})" for name in COHORTS])
        effect_ax.set_xlabel("Difference in change (percentage points)", color=MUTED, labelpad=7)
        effect_ax.axvline(0, color=MUTED, linestyle=(0, (2, 2)), linewidth=1)
        for y, cohort in zip((2, 1, 0), COHORTS, strict=True):
            value, (lo, hi) = effects[cohort]
            effect_ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], marker="o", linestyle="none",
                               color=RANK_COLOR, markerfacecolor=RANK_COLOR if cohort == "all" else "white",
                               markeredgewidth=1.25, markersize=6, linewidth=1.5, capsize=3)

        for ax in (rank_ax, incidence_ax, effect_ax):
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(length=0, pad=6, labelsize=9, colors=MUTED)

        arm_legend = [
            Line2D([], [], color=INK, linestyle=line, marker=marker, markersize=5,
                   markerfacecolor=INK if marker == "o" else "white", label=f"Top-four {label}")
            for line, marker, label in ARM_STYLE.values()
        ]
        fig.legend(handles=arm_legend, ncols=2, loc="upper left", bbox_to_anchor=(.060, .836),
                   frameon=False, labelcolor=MUTED, handlelength=2.15, fontsize=8.8, columnspacing=1.35)
        fig.add_artist(Line2D((.065, .961), (.143, .143), transform=fig.transFigure, color=GRID, linewidth=.85))
        fig.text(.065, .107, "Pair ordering scores keys before selection. Panel B measures shortlist entry.",
                 color=MUTED, fontsize=8.6, va="center")
        fig.text(.065, .067, "Intervals resample paired families within the fixed cohort mix (pointwise 95%).",
                 color=MUTED, fontsize=8.6, va="center")
        metadata = f"HotpotQA matched same-article null development receipt SHA-256 {PIN}"
        fig.savefig(paths[0], dpi=240, metadata={"Description": metadata, "Software": "Matplotlib"})
        fig.savefig(paths[1], metadata={"Subject": metadata, "CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output stem")
    args = parser.parse_args()
    render(args.receipt, args.output)
