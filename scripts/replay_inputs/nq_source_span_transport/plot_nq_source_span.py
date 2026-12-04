"""Render the verified Natural Questions source-span aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter


RESULT_SHA = "32c86af1e04299803fd55ca197b1dead8c3c335e001a0f731e3f5a50850dcb5d"
PROTO_SHA = "56ed4673639fee17599b5f32fd38ee341977f3e6c6c88a9f8bdf53cfa66d39ae"
FIT_IDS = ("731201", "731211", "731221")
CUTS = ("embedding", "post_block16")
GROUPS = ("W", "C", "union")
PRIMARY = ("W", "W_minus_C", "union")
COLORS = {"embedding": "#33628c", "post_block16": "#087460"}
MARKERS = {"embedding": "o", "post_block16": "D"}
INK, MUTED, GRID = "#132f3e", "#46606b", "#dce6ec"
TITLE = "Witness-span swaps move answer likelihood after block 16"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-13, rel_tol=1e-13)


def numeric(row, interval_name):
    mean, (low, high) = row["mean"], row[interval_name]
    fits = row["by_fit"]
    require(set(fits) == set(FIT_IDS) and all(math.isfinite(x) for x in (mean, low, high, *fits.values()))
            and low <= mean <= high and close(fmean(fits.values()), mean), "invalid fit points or interval")
    return mean, low, high


def read_receipt(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected == RESULT_SHA, "source-span aggregate checksum differs")
    result = json.loads(raw)
    require(result["study"] == "kam-nq-source-span-transport-development-result-v1"
            and result["protocol_sha256"] == PROTO_SHA and result["arm"] == "top4-silu" and result["age"] == 256
            and set(result["fit_receipts"]) == set(FIT_IDS) and result["source_articles"] == 52
            and result["source_geometry"]["articles"] == 52 and result["source_geometry"]["articles_by_width"] == {"2k-4k": 26, "4k-8k": 26}
            and result["units"]["mean"] == "nats_per_answer_token" and result["development_only"] is True
            and result["held_confirmation_run"] is False and result["article_geometry_filter_used"] is False
            and result["embedding_union_full_words_exact"] is True and result["embedding_union_likelihood_checks"] == 52 * 3 * 2
            and result["archive_stock_summaries_exact"] is True and result["source_replacement_words_exact"] is True,
            "native scope, source completeness or exact embedding check differs")
    require(result["bootstrap"] == {"draws": 20_000, "seed": 901257, "generator": "PCG64",
                                    "unit": "whole_article", "fixed_fits_averaged_within_article": True},
            "the preregistered whole-article bootstrap differs")
    body = result["measures"]["mean"]
    controls = {cut: {} for cut in CUTS}
    for cut in CUTS:
        for group in GROUPS:
            leaf = body["cuts"][cut]["groups"][group]
            transport = leaf["signed_transport"]
            for fit in FIT_IDS:
                require(close(transport["by_fit"][fit], (leaf["acquisition"]["by_fit"][fit] + leaf["loss"]["by_fit"][fit]) / 2.),
                        "row transport is not the average opposing effect")
            controls[cut][group] = numeric(transport, "pointwise_ci95")
    stock = numeric(body["stock_sham_minus_removed"], "pointwise_ci95")
    require(all(close(a, b) for a, b in zip(stock, controls["embedding"]["union"], strict=True)),
            "embedding union does not reproduce the stock contrast")
    primary = result["primary"]
    require(primary["cut"] == "post_block16" and primary["metric"] == "mean" and primary["family"] == list(PRIMARY)
            and primary["method"] == "unstudentized_max_abs_centered_whole_article_bootstrap", "unexpected primary interval family")
    focus = {name: numeric(primary["estimates"][name], "simultaneous_ci95") for name in PRIMARY}
    radius = primary["simultaneous_radius"]
    require(all(close(point - low, radius) and close(high - point, radius) for point, low, high in focus.values())
            and close(focus["W"][0], controls["post_block16"]["W"][0])
            and close(focus["union"][0], controls["post_block16"]["union"][0])
            and close(focus["W"][0] - controls["post_block16"]["C"][0], focus["W_minus_C"][0]),
            "primary interval centers or common simultaneous radius do not reproduce")
    decision = result["decision"]
    require(decision["source_transport_passed"] is True and decision["stock_gate_passed"] is True
            and decision["witness_target"] == .10 and focus["W"][0] >= .10 and focus["W"][1] > 0.
            and focus["W_minus_C"][1] > 0.
            and all(primary["estimates"][name]["by_fit"][fit] > 0. for name in ("W", "W_minus_C") for fit in FIT_IDS),
            "the reported development decision does not close")
    return controls, focus, result["embedding_union_likelihood_checks"]


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def number(value):
    return f"{value:.3f}".replace("-", "−")


def panel(axis, header, explainer, labels, x_bounds, ticks):
    axis.set_xlim(x_bounds)
    axis.set_ylim(2.65, -.58)
    axis.set_yticks(range(3), labels=labels)
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace("-", "−")))
    axis.grid(axis="x", linewidth=.8, color=GRID, zorder=0)
    axis.axvline(0., color="#738b98", linewidth=1., zorder=2)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, labelsize=8.8, pad=6, labelcolor=MUTED)
    axis.tick_params(axis="y", labelsize=9.6, pad=8, labelcolor=INK)
    axis.text(0., 1.20, header, transform=axis.transAxes, ha="left", va="bottom", fontsize=11.1, weight="bold")
    axis.text(0., 1.11, explainer, transform=axis.transAxes, ha="left", va="bottom", fontsize=8.65, color=MUTED)


def errorbar(axis, estimate, y, cut):
    point, low, high = estimate
    axis.errorbar(point, y, xerr=[[point - low], [high - point]], fmt=MARKERS[cut], color=COLORS[cut], capsize=3.5,
                  markersize=5.4, markeredgewidth=.95, elinewidth=1.35,
                  markerfacecolor="white" if cut == "embedding" else COLORS[cut], zorder=4)


def draw(controls, primary, exact_count, out):
    style = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
             "pdf.fonttype": 42, "figure.facecolor": "white"}
    with plt.rc_context(style):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.65, 4.0), gridspec_kw={"width_ratios": (1.08, 1.)})
        fig.subplots_adjust(left=.154, right=.974, bottom=.292, top=.650, wspace=.51)
        fig.text(.045, .96, TITLE, fontsize=15.1, weight="bold", va="top")
        fig.text(.045, .876, "Natural Questions, 52 development articles and three fixed top-four SiLU fits at update 256",
                 fontsize=9.2, color=MUTED, va="top")

        panel(a, "A   Signed transport at each cut", "Pointwise 95% intervals",
              ("Witness (W)", "Control (C)", "Both (W ∪ C)"),
              (-.23, 2.43), (0., .5, 1., 1.5, 2.))
        for y, group in enumerate(GROUPS):
            for cut, offset in zip(CUTS, (-.19, .19), strict=True):
                point, low, high = controls[cut][group]
                errorbar(a, controls[cut][group], y + offset, cut)
                label = signed(point)
                if cut == "post_block16" and group == "C":
                    label += f"  [{number(low)}, {number(high)}]"
                a.text(high + .049, y + offset, label, color=COLORS[cut], va="center", fontsize=8.5, weight="bold")
        a.legend(handles=[Line2D([], [], color=COLORS[cut], marker=MARKERS[cut], linestyle="none",
                                markerfacecolor="white" if cut == "embedding" else COLORS[cut], markersize=5.3, label=label)
                          for cut, label in zip(CUTS, ("Embedding", "After block 16"), strict=True)],
                 bbox_to_anchor=(-.035, -.25), loc="upper left", frameon=False, ncol=2, columnspacing=1.2, handletextpad=.4,
                 fontsize=8.65, borderaxespad=0., labelcolor=INK)

        panel(b, "B   Registered block-16 contrasts", "Simultaneous 95% intervals",
              ("Witness", "Witness − control", "Both"),
              (-.035, 1.64), (0., .25, .5, .75, 1., 1.25, 1.5))
        for y, name in enumerate(PRIMARY):
            point, lo, hi = primary[name]
            errorbar(b, (point, lo, hi), y -.10, "post_block16")
            b.text(point, y + .20, f"{signed(point)}  [{number(lo)}, {number(hi)}]",
                   color=COLORS["post_block16"], fontsize=8.6, weight="bold", ha="center", va="center")

        fig.text(.507, .174, "Teacher-forced nats per answer token", fontsize=9.1, color=INK, va="center")
        fig.text(.045, .097, f"The embedding union reproduced {exact_count}/{exact_count} opposite-prompt likelihood vectors exactly.",
                 fontsize=8.7, color=MUTED, va="center")
        fig.text(.045, .044, "Each swap used opposite-prompt activations at the original source positions.",
                 fontsize=8.7, color=MUTED, va="center")
        fig.savefig(out.with_suffix(".png"), dpi=300,
                    metadata={"Title": TITLE, "Description": f"Verified aggregate SHA-256 {RESULT_SHA}"})
        fig.savefig(out.with_suffix(".pdf"),
                    metadata={"Title": TITLE, "Subject": f"Verified aggregate SHA-256 {RESULT_SHA}",
                              "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    draw(*read_receipt(args.receipt, args.sha256), args.output_prefix)


if __name__ == "__main__":
    main()
