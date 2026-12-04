"""Recompute and plot the frozen whole-operator shape summary."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

RECEIPT_SHA = "1e6e9dcbfd2436079c794d1fe132868599333cfa82374605e21d46b0ebfc665c"
PROTOCOL_SHA = "ee8ac34f8927de7e14a55902bbada1ff123cbeba77fde83427e43e8ac93659eb"
AUTHORITY_SHA = "e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477"
SEEDS, LAYERS, AGES = (731201, 731211, 731221), (7, 15, 23, 31), (64, 128, 192, 256)
ARMS, LABELS = ("top4-linear", "top4-silu"), ("Linear", "SiLU")
EXAMPLE, PRACTICAL = (731201, 7), .05
INK, MUTED, GRID = "#1b2d38", "#4c6575", "#dce7ec"
INSIDE, OUTSIDE, EFFECT, POOLED = "#507083", "#0c7181", "#294756", "#a34825"
SHADE = "#b9e0e3"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite(value, low, high=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def close(a, b, absolute=2e-14):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=absolute)


def pinned_receipt(path):
    encoded = path.read_bytes()
    raw = gzip.decompress(encoded) if encoded.startswith(b"\x1f\x8b") else encoded
    need(sha256(raw).hexdigest() == RECEIPT_SHA, "Input does not match the frozen aggregate SHA-256")
    return json.loads(raw)


def check_site(site):
    sine, cosine = (site[key] for key in ("early_sine", "early_cosine"))
    g_norms = site["value_map_norms"]
    need(site["early_span_dimension"] == 2 and finite(sine, 0., 1.) and sine > .001 and finite(cosine, -1., 1.)
         and type(g_norms) is list and len(g_norms) == 4 and all(finite(value, 0.) and value > 0. for value in g_norms)
         and min(g_norms) > 1e-10 * max(g_norms), "Unresolved early span or whole-map normalization")
    early_circle = abs(sine**2 + cosine**2 - 1.)
    need(early_circle <= 2e-11, "Early angle components do not reproduce the unit-circle identity")
    total, inside, outside = (site[key] for key in ("late_normalized_chord", "late_early_span_component", "late_novel_shape"))
    need(total > 1e-10 and all(finite(value, 0., 2. + 2e-11) for value in (total, inside, outside)), "Invalid chord component lengths")
    residual_share = outside**2 / total**2
    pythagoras = abs(total**2 - (inside**2 + outside**2))
    recorded_error = site["pythagoras_absolute_error"]
    need(pythagoras <= 2e-11 and finite(recorded_error, 0., 2e-11) and close(pythagoras, recorded_error)
         and finite(site["late_novel_energy_fraction"], 0., 1.) and close(site["late_novel_energy_fraction"], residual_share),
         "Late chord lengths and squared fraction are inconsistent")
    independent = site["independent_gram_novel_shape_squared"]
    error = abs(outside**2 - independent)
    allowance = 2e-11 + 128. * sys.float_info.epsilon / (sine * sine)
    need(finite(independent, -2e-11, 4. + 2e-11) and error <= allowance
         and close(allowance, site["independent_gram_residual_allowance"], 1e-21)
         and close(error, site["independent_gram_residual_abs_error"])
         and finite(site["independent_normalized_gram_max_abs_error"], 0., 2e-11)
         and finite(site["orthogonality_max_abs"], 0., 2e-11), "Independent Gram or orthogonality guard disagrees")
    return {"total": total, "inside": inside, "outside": outside, "share": residual_share,
            "pythagoras_error": pythagoras, "early_unit_circle_error": early_circle, "independent_gram_error": error}


def extract(receipt):
    need(receipt["study"] == "kam-live-token-late-operator-shape-v1" and receipt["protocol_sha256"] == PROTOCOL_SHA
         and receipt["training_authority_sha256"] == AUTHORITY_SHA and tuple(receipt["seeds"]) == SEEDS
         and tuple(receipt["layers"]) == LAYERS and tuple(receipt["ages"]) == AGES and tuple(receipt["arms"]) == ARMS
         and receipt["checkpoint_count"] == len(SEEDS) * len(ARMS) * len(AGES)
         and receipt["model_loaded"] is receipt["optimization_run"] is receipt["outcomes_opened"] is False,
         "Wrong frozen geometry authority")
    fits = receipt["fits"]
    need([row["seed"] for row in fits] == list(SEEDS), "Paired fit roster changed")
    rows = {}
    for fit in fits:
        need(set(fit["arms"]) == set(ARMS), "Incomplete matched fit")
        for arm in ARMS:
            branch = fit["arms"][arm]
            need([site["layer"] for site in branch["sites"]] == list(LAYERS)
                 and set(branch["checkpoint_sha256"]) == set(map(str, AGES)), "Incomplete fit site/checkpoint registry")
            for site in branch["sites"]:
                rows[fit["seed"], arm, site["layer"]] = check_site(site)
    deltas, means = {}, {}
    primary = receipt["primary"]
    need(set(primary["by_fixed_seed"]) == set(map(str, SEEDS)) and primary["target"] == PRACTICAL, "Wrong registered primary")
    for seed in SEEDS:
        deltas[seed] = {layer: rows[seed, ARMS[1], layer]["outside"] - rows[seed, ARMS[0], layer]["outside"] for layer in LAYERS}
        means[seed] = mean(deltas[seed].values())
        old = primary["by_fixed_seed"][str(seed)]
        need(set(old["site_differences"]) == set(map(str, LAYERS))
             and all(close(value, old["site_differences"][str(layer)]) for layer, value in deltas[seed].items())
             and close(means[seed], old["mean_difference"]), "A registered within-fit contrast did not reproduce")
    total_mean = mean(means.values())
    every_positive = all(value > 0. for value in means.values())
    passes = every_positive and total_mean >= PRACTICAL
    need(close(total_mean, primary["mean_silu_minus_linear"]) and primary["all_fixed_fit_differences_positive"] is every_positive
         and primary["selective_late_shape_departure_supported"] is passes, "Primary paired decision did not reproduce")
    examples = {arm: rows[EXAMPLE[0], arm, EXAMPLE[1]] for arm in ARMS}
    pooled = {arm: {metric: mean(rows[seed, arm, layer][metric] for seed in SEEDS for layer in LAYERS)
                    for metric in ("total", "inside", "outside", "share")} for arm in ARMS}
    return {"examples": examples, "pooled": pooled, "site_differences": deltas, "seed_means": means, "paired_mean": total_mean,
            "positive_fits": sum(value > 0 for value in means.values()), "gate_passes": passes,
            "verified_site_count": len(rows), "maximum_pythagoras_absolute_error": max(row["pythagoras_error"] for row in rows.values()),
            "maximum_early_unit_circle_error": max(row["early_unit_circle_error"] for row in rows.values()),
            "maximum_independent_gram_error": max(row["independent_gram_error"] for row in rows.values())}


def style(axis, grid):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linewidth=.8)
    axis.tick_params(axis="both", which="both", length=0, labelsize=9, pad=5, colors=MUTED)


def triangle(axis, summary, title):
    a, b, c = (summary[name] for name in ("inside", "outside", "total"))
    axis.set(xlim=(0., .032), ylim=(-.009, .100), xticks=[], yticks=[], aspect="equal", anchor="W")
    axis.set_axis_off()
    axis.fill([0., a, a], [0., 0., b], facecolor=SHADE, alpha=.67)
    axis.plot([0., a], [0., 0.], color=INSIDE, linewidth=2.6, solid_capstyle="round")
    axis.plot([a, a], [0., b], color=OUTSIDE, linewidth=2.6, solid_capstyle="round")
    axis.plot([0., a], [0., b], color=INK, linewidth=1.25, linestyle=(0, (2.7, 2.3)))
    square = .00265
    axis.plot([a-square, a-square, a], [0, square, square], color=MUTED, linewidth=.95)
    axis.scatter([0, a], [0, b], color=INK, s=16., zorder=4, clip_on=False)
    axis.text(.0, .106, title, color=INK, fontsize=10.2, fontweight="bold", va="top", clip_on=False)
    axis.text(a * .5, -.0063, f"{a:.5f}", ha="center", va="center", color=INSIDE, fontsize=8.8)
    axis.text(a + .0037, b * .47, f"{b:.5f}", ha="left", va="center", color=OUTSIDE, fontsize=8.8)
    axis.text(a + .0037, b * .735, f"Chord\n{c:.5f}", ha="left", va="center", color=INK, fontsize=8.65, linespacing=1.25)


def pooled_bars(axis, pooled):
    shares = [pooled[arm]["share"] for arm in ARMS]
    ticks = (1, 0)
    inside = [1. - value for value in shares]
    axis.barh(ticks, inside, height=.38, color=INSIDE, alpha=.8, zorder=3)
    axis.barh(ticks, shares, left=inside, height=.38, color=OUTSIDE, zorder=3)
    style(axis, "x")
    axis.set(xlim=(0., 1.), ylim=(-.5, 1.55), yticks=ticks, yticklabels=LABELS, xticks=(0, .25, .5, .75, 1.))
    axis.tick_params(axis="y", pad=8)
    axis.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    axis.set_xlabel("Mean share of squared late chord", fontsize=9.1, color=INK, labelpad=6)
    for y, share in zip(ticks, shares, strict=True):
        axis.text(.974, y, f"{100 * share:.2f}% outside", ha="right", va="center", color="white", fontsize=9.7, fontweight="bold")


def signed(value, decimals):
    return format(value, f"+.{decimals}f").replace("-", "−")


def draw_pairs(axis, data):
    styles = ("o", "s", "^", "v")
    positions = dict(zip(SEEDS, (3, 2, 1), strict=True))
    axis.axvline(0., color=MUTED, linewidth=1.05, linestyle=(0, (2, 2)), zorder=2)
    for seed, row in positions.items():
        for marker, layer, offset in zip(styles, LAYERS, (-.135, -.045, .045, .135), strict=True):
            difference = data["site_differences"][seed][layer]
            axis.scatter(difference, row + offset, s=44, edgecolors=INSIDE, facecolors="white", linewidths=1.35,
                         marker=marker, zorder=4)
        axis.scatter(data["seed_means"][seed], row, s=48, color=EFFECT, marker="D", zorder=5)
    axis.scatter(data["paired_mean"], 0, s=53, color=POOLED, marker="D", zorder=5)
    style(axis, "x")
    axis.set(ylim=(-.53, 3.5), xlim=(-.00051, .00069), yticks=(3, 2, 1, 0),
             yticklabels=(*SEEDS, "Pooled"), xticks=[-.0004, -.0002, 0., .0002, .0004, .0006])
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 1e4:g}".replace("-", "−")))
    axis.set_xlabel("SiLU − linear outside-plane length (×10⁻⁴)", color=INK, fontsize=9.3, labelpad=6)
    return [Line2D([], [], marker=mark, color=INSIDE, markerfacecolor="white", linestyle="none", markersize=5.1,
                   label=f"Layer {layer}") for mark, layer in zip(styles, LAYERS, strict=True)] + [
               Line2D([], [], marker="D", color=EFFECT, linestyle="none", markersize=5.2, label="Fit mean")]


def draw(data, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}):
        fig = plt.figure(figsize=(11.2, 7.), facecolor="white")
        fig.text(.066, .953, "Both late value maps move outside their early plane", fontsize=18., fontweight="bold", color=INK, va="top")
        fig.text(.066, .898, "Normalized whole-map motion from update 192 to 256 · early plane spans updates 64 and 128",
                 fontsize=10., color=MUTED, va="top")
        for x, y, title in ((.103, .837, "A   Late displacement at seed 731201, layer 7"),
                            (.574, .837, "B   Across three fits and four sites"),
                            (.103, .430, "C   Paired outside-plane length differences")):
            fig.text(x, y, title, color=INK, fontsize=11.7, fontweight="bold")
        for x, arm, label in zip((.119, .333), ARMS, LABELS, strict=True):
            example = fig.add_axes((x, .487, .16, .291))
            triangle(example, data["examples"][arm], label)
        handles = [Line2D([], [], color=INSIDE, linewidth=2.4, label="Inside-plane length"),
                   Line2D([], [], color=OUTSIDE, linewidth=2.4, label="Outside-plane length"),
                   Line2D([], [], color=INK, linewidth=1.4, linestyle="--", label="Whole chord")]
        legend = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.097, .456), frameon=False,
                            ncol=3, fontsize=8.35, handlelength=1.6, handletextpad=.48, columnspacing=.85)
        for title in legend.get_texts():
            title.set_color(MUTED)

        bars = fig.add_axes((.613, .588, .333, .175))
        pooled_bars(bars, data["pooled"])
        fig.text(.614, .485, f"Mean chord   Linear {data['pooled'][ARMS[0]]['total']:.5f}   ·   SiLU {data['pooled'][ARMS[1]]['total']:.5f}",
                 color=MUTED, fontsize=9.0)

        paired = fig.add_axes((.165, .145, .471, .206))
        layer_key = draw_pairs(paired, data)
        layer_legend = fig.legend(handles=layer_key, loc="lower left", bbox_to_anchor=(.104, .368), frameon=False,
                                  ncol=5, fontsize=8.1, handlelength=1.3, handletextpad=.48, columnspacing=.83)
        for title in layer_legend.get_texts():
            title.set_color(MUTED)
        callout = fig.add_axes((.704, .143, .253, .218))
        callout.set_axis_off()
        callout.text(0., .95, "Paired mean", fontsize=10.8, fontweight="bold", color=INK, va="top")
        callout.text(0., .71, signed(data["paired_mean"], 8), fontsize=19., fontweight="bold", color=POOLED, va="center")
        callout.text(0., .51, f"Registered minimum   +{PRACTICAL:g}", fontsize=9.2, color=INK, va="center")
        callout.text(0., .36, f"Positive in {data['positive_fits']}/3 fixed fits. Gate missed.", fontsize=9.2, color=MUTED, va="center")
        callout.text(0., .165, "Each site is paired within one fit.", fontsize=8.55, color=MUTED, va="center")
        fig.text(.066, .049, "The two legs are component lengths, in the same units. The early plane is specific to each fit, site, and arm.",
                 color=MUTED, fontsize=8.5)
        title = "Normalized late whole-operator shape and its paired comparison"
        provenance = f"Aggregate SHA-256 {RECEIPT_SHA}"
        try:
            fig.savefig(output.with_suffix(".png"), dpi=300,
                        metadata={"Software": "KAM scientific figures", "Description": provenance})
            fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "Title": title,
                                                               "Subject": provenance, "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = extract(pinned_receipt(args.receipt))
    if args.output is not None:
        need(not any(args.output.with_suffix(ext).exists() for ext in (".pdf", ".png")), "Fresh output prefix required")
        draw(result, args.output)
    print(json.dumps({k: result[k] for k in ("verified_site_count", "maximum_pythagoras_absolute_error",
                                             "maximum_early_unit_circle_error", "maximum_independent_gram_error",
                                             "paired_mean", "positive_fits", "gate_passes")}, sort_keys=True))


if __name__ == "__main__":
    main()
