"""Render learning curves and primary contrasts from the sealed clause-pair receipt."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

STUDY = "kam-generated-clause-pair-covariance-v1"
PROTOCOL_SHA256 = "97332b9b28b0996239b9991e58b87d589b1bd2a32e694e96673c06f86ab88a34"
AGES = (32, 64, 128, 256)
SEEDS = tuple(str(seed) for seed in range(731301, 731313))
FAMILIES_PER_FIT = 2048
N = len(SEEDS) * FAMILIES_PER_FIT
MODES = ("product", "context_silu", "context_square")
SWAP = "fixed_product_partner_swap"
INK, MUTED, GRID = "#1c2d39", "#506473", "#dce7ec"
PRODUCT, SILU = "#086c7e", "#a34325"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(x, y):
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=2e-14)


def decode_counts(receipt):
    require(receipt["study"] == STUDY and receipt["phase"] == "held-aggregate"
            and receipt["protocol_sha256"] == PROTOCOL_SHA256 and tuple(receipt["ages"]) == AGES
            and tuple(map(str, receipt["seeds"])) == SEEDS and receipt["views_per_family"] == 2
            and receipt["trainable_parameters_per_arm"] == 68,
            "Unexpected received experiment, baseline or frozen denominator")
    roles = receipt["roles"]
    require(set(roles) == {"id", "shifted"}, "Missing a held role")
    for role_name, role in roles.items():
        fits = role["strict_counts_by_fit_and_age"]
        pooled = role["pooled_strict_counts_by_age"]
        require(role["families_per_fit"] == FAMILIES_PER_FIT and set(fits) == set(SEEDS)
                and set(pooled) == set(map(str, AGES)), "Invalid held count shape")
        for age in map(str, AGES):
            arms = (*MODES, SWAP) if age == str(AGES[-1]) and role_name == "shifted" else MODES
            require(set(pooled[age]) == set(arms), "Unexpected pooled arm or age")
            for fit in fits.values():
                require(set(fit) == set(map(str, AGES)) and set(fit[age]) == set(arms)
                        and all(type(count) is int and 0 <= count <= FAMILIES_PER_FIT for count in fit[age].values()),
                        "Invalid fitted count or denominator")
                require(fit[age]["product"] == fit[age]["context_square"],
                        "The plot combines product and square only when all recorded counts agree")
            require(all(type(pooled[age][arm]) is int and pooled[age][arm] == sum(fit[age][arm] for fit in fits.values())
                        for arm in arms), "Pooled fits fail count reconstruction")
    return roles


def decode_primary(receipt, role):
    primary = receipt["shifted_age256_primary"]
    threshold, fit_gate = primary["minimum_point_effect"], primary["minimum_positive_fits"]
    require(threshold == .05 and fit_gate == 10 and primary["draws"] == 20000 and primary["draw_seed"] == 901234,
            "Unexpected paired decision rule")
    radius = primary["shared_simultaneous_radius"]
    require(isinstance(radius, (float, int)) and 0 <= radius <= 1, "Invalid simultaneous interval")
    age = str(AGES[-1])
    fits, pooled = role["strict_counts_by_fit_and_age"], role["pooled_strict_counts_by_age"][age]
    contrasts = primary["contrasts"]
    checks = []
    for arm in ("context_silu", SWAP):
        contrast = contrasts[f"product_minus_{arm}"]
        estimate = (pooled["product"] - pooled[arm]) / N
        effects = {fit: (counts[age]["product"] - counts[age][arm]) / FAMILIES_PER_FIT for fit, counts in fits.items()}
        positive = sum(value > 0 for value in effects.values())
        lo, hi = contrast["simultaneous_95_interval"]
        passed = estimate >= threshold and lo > 0 and positive >= fit_gate
        require(near(estimate, contrast["mean"]) and near(lo, estimate - radius) and near(hi, estimate + radius)
                and positive == contrast["positive_fits"] and contrast["passed"] is passed
                and effects == contrast["fit_effects"], "Contrasts or decision disagree with frozen counts")
        checks.append(passed)
    require(primary["passes_both"] is all(checks), "Invalid joint decision flag")
    return primary


def percent(value, *_):
    return f"{value:g}%"


def format_effect(contrast):
    points = (contrast["mean"], *contrast["simultaneous_95_interval"])
    number = [f"{100 * value:+.2f}".replace("-", "−") for value in points]
    return f"{number[0]} pp  [{number[1]}, {number[2]}]"


def style(axis, *, grid):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, labelsize=10, colors=MUTED, pad=6)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linewidth=.8)


def curves(axis, role, *, shifted):
    pooled = role["pooled_strict_counts_by_age"]
    for arm, color, marker, size in (("context_silu", SILU, "s", 5.2), ("product", PRODUCT, "o", 7.2)):
        y = [100 * (N - pooled[str(age)][arm]) / N for age in AGES]
        axis.plot(range(len(AGES)), y, color=color, linewidth=2, marker=marker, markersize=size,
                  markerfacecolor="white" if arm == "product" else color, markeredgewidth=1.5,
                  linestyle="-" if arm == "product" else (0, (3, 2)), zorder=3 if arm == "product" else 2)
    axis.set(xlim=(-.18, 3.18), xticks=range(len(AGES)), xticklabels=AGES)
    if shifted:
        axis.set_yscale("symlog", linthresh=.05, linscale=.7)
        axis.set(ylim=(-.009, 5.8), yticks=[0, .05, .2, 1, 4])
        axis.set_ylabel("Strict family error · log above 0.05%", color=MUTED, fontsize=9.5)
    else:
        axis.set(ylim=(-.009, .133), yticks=[0, .04, .08, .12])
        axis.set_ylabel("Strict family error · linear scale", color=MUTED, fontsize=9.5)
    style(axis, grid="y")
    axis.minorticks_off()
    axis.yaxis.set_major_formatter(FuncFormatter(percent))
    axis.set_xlabel("Training updates", color=INK, fontsize=9.5, labelpad=6)


def contrast_plot(axis, contrast):
    effect = 100 * contrast["mean"]
    low, high = (100 * x for x in contrast["simultaneous_95_interval"])
    left = min(-.4, low - .06)
    right = max(.075, high + .06)
    axis.set(xlim=(left, right), ylim=(-.42, .42), yticks=[], xticks=[-.4, -.3, -.2, -.1, 0])
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}".replace("-", "−")))
    style(axis, grid="x")
    axis.axvline(0, linewidth=1.3, color=MUTED, linestyle=(0, (3, 2)))
    axis.hlines(0, low, high, color=PRODUCT, linewidth=2)
    axis.vlines([low, high], -.095, .095, color=PRODUCT, linewidth=1.7)
    axis.scatter(effect, 0, s=55, marker="D", color=PRODUCT, zorder=3)
    axis.set_xlabel("Product − contextual SiLU (percentage points)", fontsize=9.5, color=INK, labelpad=6)


def draw(roles, primary, receipt_sha, prefix):
    contrasts = primary["contrasts"]
    silu = contrasts["product_minus_context_silu"]
    partner = contrasts[f"product_minus_{SWAP}"]
    style_settings = {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}
    with plt.rc_context(style_settings):
        fig = plt.figure(figsize=(10.3, 6.3), facecolor="white")
        fig.text(.067, .953, "The product leads early on noisier clauses", va="top",
                 fontsize=18, fontweight="bold", color=INK)
        fig.text(.067, .903, "Generated clause comparisons · 12 fixed fits · 2,048 held families per fit and condition",
                 va="top", fontsize=9.8, color=MUTED)
        handles = [Line2D([], [], color=PRODUCT, linewidth=2, marker="o", markerfacecolor="white",
                          markeredgewidth=1.5, label="Product and square (matching counts)"),
                   Line2D([], [], color=SILU, linewidth=2, linestyle=(0, (3, 2)), marker="s", label="Contextual SiLU")]
        legend = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.062, .872), ncol=2,
                            frameon=False, fontsize=9.7, handlelength=2.75, columnspacing=2.2)
        for label in legend.get_texts():
            label.set_color(INK)
        for column, role in (((.144, .385, .331, .340), "id"), ((.623, .385, .331, .340), "shifted")):
            axis = fig.add_axes(column)
            shifted = role == "shifted"
            curves(axis, roles[role], shifted=shifted)
            axis.set_title("B   Irrelevant noise doubled" if shifted else "A   Held at training noise level",
                           loc="left", pad=8, fontsize=12, color=INK, fontweight="bold")

        detail = fig.add_axes((.144, .141, .434, .103))
        detail.set_title("C   Shifted endpoint · update 256", loc="left", pad=8,
                         fontsize=12, color=INK, fontweight="bold")
        contrast_plot(detail, silu)
        fig.text(.633, .251, format_effect(silu), fontsize=12, fontweight="bold", color=INK)
        fig.text(.633, .215, f"95% simultaneous interval · positive in {silu['positive_fits']}/12 fits",
                 fontsize=9.1, color=MUTED)
        fig.text(.633, .179, f"Partner swap contrast  {format_effect(partner)}",
                 fontsize=9.1, color=MUTED)
        fig.text(.633, .143, "Registered +5 pp joint threshold missed",
                 fontsize=9.1, color=MUTED)
        fig.text(.067, .045,
                 "Strict correctness requires both clause labelings. Intervals resample paired families within each fixed fit.",
                 fontsize=8.9, color=MUTED)
        title = "Generated clause-pair learning curves and paired contrasts"
        provenance = f"Sealed aggregate SHA-256 {receipt_sha}"
        try:
            fig.savefig(prefix.with_suffix(".png"), dpi=300,
                        metadata={"Software": "KAM scientific figures", "Description": provenance})
            fig.savefig(prefix.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None,
                                                               "ModDate": None, "Title": title, "Subject": provenance})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    encoded = args.receipt.read_bytes()
    require(hashlib.sha256(encoded).hexdigest() == args.receipt_sha256, "Receipt SHA-256 differs from authority")
    receipt = json.loads(encoded)
    roles = decode_counts(receipt)
    draw(roles, decode_primary(receipt, roles["shifted"]), args.receipt_sha256, args.output)


if __name__ == "__main__":
    main()
