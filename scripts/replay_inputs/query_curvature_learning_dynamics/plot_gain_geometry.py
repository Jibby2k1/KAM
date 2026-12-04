"""Render archived query-head geometry from the authenticated safe receipt."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter


RECEIPT_SHA256 = "2fa554e16e6a18748e81064f4cdf952bfb415d07f9001b082d3b51480bea758c"
INK, MUTED, GRID = "#202a36", "#505e6b", "#e3e9ed"
SILU, QUADRATIC = "#8556a0", "#217357"
CURVES = (
    ("silu_double", "SiLU 2×", SILU, "o", True),
    ("silu", "SiLU 1×", SILU, "o", False),
    ("quadratic", "Quadratic 1×", QUADRATIC, "s", True),
    ("quadratic_half", "Quadratic ½×", QUADRATIC, "s", False),
)
AGES = (8, 32, 96, 256)
NUISANCE = (0., .42, .84)


def read(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != RECEIPT_SHA256:
        raise ValueError("geometry receipt differs from the authenticated archive replay")
    result = json.loads(raw)
    design, provenance = result["design"], result["provenance"]
    if (tuple(design["ages"]) != (0, *AGES) or len(design["seeds"]) != 12
            or tuple(design["isotropic_nuisance_standard_deviations"]) != NUISANCE
            or design["per_fit_surface_shape_nuisance_p_q"] != [3, 4, 4]
            or provenance["checkpoint_states_measured"] != 240 or provenance["held_panels_or_scores_read"]):
        raise ValueError("geometry plotting dimensions or source role changed")
    return result


def draw_paths(ax, data):
    for arm, _, color, marker, solid in CURVES:
        x, values, extent = data(arm)
        if extent is not None:
            low, high = extent
            ax.fill_between(x, low, high, color=color, linewidth=0, alpha=.13 if solid else .08, zorder=1)
        ax.plot(x, values, color=color, linestyle="-" if solid else "--", marker=marker,
                markerfacecolor=color if solid else "white", markeredgewidth=.9,
                linewidth=1.65, markersize=4.5, zorder=3 if solid else 4)


def age_series(receipt, arm, metric):
    groups = [receipt["by_arm_age"][arm][str(age)]["scalar_summary"][metric] for age in AGES]
    for group in groups:
        lo, middle, hi = (group[key] for key in ("minimum", "mean", "maximum"))
        if group["defined_seeds"] != 12 or not (all(map(math.isfinite, (lo, middle, hi))) and lo <= middle + 1e-14 and middle <= hi + 1e-14):
            raise ValueError("missing or invalid descriptive seed summary")
    return AGES, [group["mean"] for group in groups], ([group["minimum"] for group in groups],
                                                     [group["maximum"] for group in groups])


def final_profile(receipt, arm):
    final = receipt["by_arm_age"][arm]["256"]
    profile = final["surface_mean_by_nuisance_p_q"]["normalized"]
    if final["normalization_counts"]["positive"] != 12 or len(profile) != len(NUISANCE):
        raise ValueError("final surface does not cover the complete roster")
    return NUISANCE, [mean(value for row in grid for value in row) for grid in profile], None


def style_axis(ax, title, ylabel):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.85)
    ax.tick_params(axis="both", length=0, pad=6, labelcolor=MUTED, labelsize=9.6)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title(title, loc="left", color=INK, fontsize=11.2, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=9.8, labelpad=8)


def render(result, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (alignment, retention, profile) = plt.subplots(1, 3, figsize=(12.2, 5.0), facecolor="white")
        fig.subplots_adjust(left=.071, right=.972, bottom=.285, top=.735, wspace=.49)
        fig.text(.062, .944, "A shared product direction can retain different finite responses", color=INK,
                 fontsize=17, fontweight="bold", va="top")
        fig.text(.062, .862, "Generated two-factor query heads · both cues in the query · 12 paired fits per arm",
                 color=MUTED, fontsize=10.4, va="top")

        style_axis(alignment, "A   Product direction at the origin", "Signed Frobenius cosine")
        draw_paths(alignment, lambda arm: age_series(result, arm, "signed_product_alignment"))
        alignment.set(ylim=(0.1, 1.02), yticks=(.2, .4, .6, .8, 1.))

        style_axis(retention, "B   Response retained under nuisance", "Response at 0.84 relative to zero")
        draw_paths(retention, lambda arm: age_series(result, arm, "mean_response_ratio_sigma_0p84_to_zero"))
        retention.set(ylim=(.705, 1.02), yticks=(.75, .85, .95, 1.))
        retention.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

        for ax in (alignment, retention):
            ax.set_xscale("log", base=2)
            ax.set_xlim(6.8, 295)
            ax.set_xticks(AGES, [str(age) for age in AGES])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlabel("Training updates (log₂ scale)", color=INK, fontsize=9.8, labelpad=8)

        style_axis(profile, "C   Finite response at update 256", "Response relative to zero nuisance")
        draw_paths(profile, lambda arm: final_profile(result, arm))
        profile.set(xlim=(-.045, .886), ylim=(.895, 1.0125), yticks=(.90, .925, .95, .975, 1.))
        profile.set_xticks(NUISANCE, ("0", "0.42", "0.84"))
        profile.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        profile.set_xlabel("Nuisance standard deviation", color=INK, fontsize=9.8, labelpad=8)

        handles = [Line2D([], [], label=label, color=color, marker=marker, markersize=5.0, markeredgewidth=.9,
                          markerfacecolor=color if solid else "white", linestyle="-" if solid else "--")
                   for _, label, color, marker, solid in CURVES]
        fig.legend(handles=handles, ncols=4, loc="center", bbox_to_anchor=(.5, .154), frameon=False,
                   handlelength=1.65, handletextpad=.5, columnspacing=1.9, labelcolor=MUTED, fontsize=9.5)
        fig.text(.062, .072, "Lines show fit means. Shading in A and B spans the minimum to maximum fit. Update 0 has zero Hessian and contrast.",
                 color=MUTED, fontsize=8.8)
        fig.text(.062, .037, "The quadratic curves overlap at 100% in B and C. C averages the 16 ordered cue pairs and normalizes within each fit.",
                 color=MUTED, fontsize=8.8)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("gain-geometry.safe.json"))
    parser.add_argument("--output", type=Path, default=script.parents[3] / "docs/demo/media/query-curvature-geometry")
    args = parser.parse_args()
    render(read(args.source), args.output)


if __name__ == "__main__":
    main()
