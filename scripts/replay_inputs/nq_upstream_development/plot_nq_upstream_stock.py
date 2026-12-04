"""Verify and plot the frozen NQ development stock and dose feasibility aggregates."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


BASE_SHA = "524c48bf70c2dd2511adc38a91d39935c6d7a8df7c4d925821544836710ac9b6"
FIT_SHA = "272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a"
PROTOCOL_SHA = "1c14bd319409b4bd03caea96955010d507a903543170bf848b4c7d66131808b4"
ARMS, AGES = ("top4-linear", "top4-silu"), ("64", "256")
SEEDS = ("731201", "731211", "731221")
BASE, LINEAR, SILU, POOLED, GATE = "#344957", "#2260A0", "#167667", "#173849", "#A34825"
INK, MUTED, GRID, TRACK = "#192E3B", "#465D69", "#E1E9ED", "#EDF2F4"


def require(check, message):
    if not check:
        raise ValueError(message)


def pinned_json(path, digest):
    encoded = path.read_bytes()
    raw = gzip.decompress(encoded) if encoded.startswith(b"\x1f\x8b") else encoded
    require(sha256(raw).hexdigest() == digest, "Aggregate bytes differ from the verified SHA-256")
    return json.loads(raw)


def interval(record, articles):
    estimate = record["mean"]
    ends = record["ci95"]
    counts = [record[name] for name in ("positive_articles", "negative_articles", "ties")]
    require(all(type(count) is int and count >= 0 for count in counts) and sum(counts) == articles
            and type(ends) is list and len(ends) == 2
            and all(type(value) is float and math.isfinite(value) for value in [estimate, *ends])
            and ends[0] <= estimate <= ends[1], "Malformed or mispaired article interval")
    return estimate, *ends


def extract(base, review):
    require(base["study"] == "kam-nq-upstream-development-base-reference-v1"
            and review["study"] == "kam-nq-upstream-development-stock-review-v1"
            and base["protocol_sha256"] == review["protocol_sha256"] == PROTOCOL_SHA
            and all(base[key] == review[key] for key in ("runtime_sha256", "wire_sha256", "fit_authority_sha256"))
            and base["source_manifest_sha256"] != review["source_manifest_sha256"],
            "Base and adapter references must bind the same source wire and their own execution manifests")
    require(base["development_reference_only"] is review["development_only"] is True
            and base["per_article_scores_exported"] is review["continuation_authorized"] is review["edit_continuations_run"] is False
            and review["continuation_plan_sha256"] == {} and base["donor_continuations"] == 0
            and base["adapter_modules_installed"] == base["adapter_weight_checkpoints_loaded"] == 0
            and base["worlds"] == ["intact", "removed", "sham"], "Development run or continuation scope differs")
    stock, physical, diagnostic = (review[key] for key in ("native_stock_score", "physical", "physical_diagnostics"))
    articles = review["source_articles"]
    source = physical["source"]
    require(source == stock["source"] and source["passed"] is True
            and source["articles"] == base["articles"] == articles == 52 and base["scored_presentations"] == 3 * articles
            and base["articles_by_width"] == source["eligible_by_band"] == {"2k-4k": 26, "4k-8k": 26},
            "Stock and base summaries do not cover the same 52 development articles")
    bootstrap = {"draws": 20_000, "generator": "PCG64", "interval": "two_sided_95_percentile", "seed": 901249}
    require(base["bootstrap"] == bootstrap and stock["bootstrap"] == {**bootstrap, "unit": "whole_article"}
            and base["units"]["mean"] == stock["units"] == stock["measures"]["mean"]["units"] == "nats_per_answer_token",
            "Unexpected bootstrap or answer-likelihood units")
    base_effect = interval(base["paired"]["sham_minus_removed"]["mean"], articles)
    mean_measure = stock["measures"]["mean"]
    adapter_effect = mean_measure["sham_minus_removed"]
    pooled = interval(adapter_effect["all"], articles)
    by_arm_age, by_fit = adapter_effect["by_arm_age"], adapter_effect["by_fit"]
    require(set(review["fit_receipts"]) == set(by_fit) == set(SEEDS) and set(by_arm_age) == set(ARMS)
            and all(set(by_arm_age[arm]) == set(AGES) for arm in ARMS), "The matched fixed fit or checkpoint roster changed")
    states = [interval(by_arm_age[arm][age], articles) for arm in ARMS for age in AGES]
    fits = [interval(by_fit[seed], articles) for seed in SEEDS]
    means = base["world_means"]
    require(math.isclose(base_effect[0], means["sham"]["mean"] - means["removed"]["mean"], abs_tol=1e-12)
            and math.isclose(pooled[0], mean_measure["world_means"]["sham"] - mean_measure["world_means"]["removed"], abs_tol=1e-12)
            and all(math.isclose(pooled[0], mean(value[0] for value in basis), abs_tol=1e-12) for basis in (states, fits)),
            "Pooling or sham-minus-removal orientation failed reconstruction")
    stock_gate = stock["target"]
    require(stock_gate == .10 and stock["passed"] is True and all(value is True for value in stock["checks"].values())
            and pooled[0] >= stock_gate and pooled[1] > 0 and all(value[0] > 0 for value in [*states, *fits]),
            "The registered stock gate or its decision changed")
    reasons = diagnostic["article_reasons"]
    require(set(reasons) == {"below_target_floor", "matched", "represented_cell_mismatch"}
            and all(type(count) is int and count >= 0 for count in reasons.values()) and sum(reasons.values()) == articles,
            "Dose categories do not partition the stock article roster")
    floor, matched = articles - reasons["below_target_floor"], reasons["matched"]
    cells = diagnostic["cell_counts"]
    require((articles, floor, matched) == (52, 31, 11) and matched == physical["admitted_articles"]
            and physical["unavailable_articles"] == articles - matched
            and physical["admitted_by_band"] == {"2k-4k": 6, "4k-8k": 5}
            and physical["required_articles"] == 24 and physical["required_each_band"] == 8
            and physical["passed"] is physical["meets_total"] is physical["meets_each_band"] is False,
            "Final represented dose cohort or decision changed")
    require(set(cells) == {"both_brackets_reached", "distinct", "evaluated", "matched", "norms_match", "radials_match"}
            and cells["evaluated"] == floor * len(ARMS) * len(AGES) * len(SEEDS) == cells["distinct"] == cells["both_brackets_reached"]
            and cells["norms_match"] == 359 and cells["radials_match"] == 326 and cells["matched"] == 322
            and cells["norms_match"] + cells["radials_match"] - cells["evaluated"] <= cells["matched"]
            <= min(cells["norms_match"], cells["radials_match"]), "Cell-level denominators or geometry checks are inconsistent")
    return {"base": base_effect, "states": states, "pooled": pooled, "stock_gate": stock_gate,
            "funnel": (articles, floor, matched), "physical_gate": physical["required_articles"], "cells": cells}


def draw_effect(ax, values):
    labels = ["Base Llama", "Linear · step 64", "Linear · step 256", "SiLU · step 64", "SiLU · step 256", "Adapters pooled"]
    styles = [(BASE, "D"), (LINEAR, "s"), (LINEAR, "s"), (SILU, "o"), (SILU, "o"), (POOLED, "D")]
    heights = (5.1, 4., 3.15, 2.05, 1.2, .02)
    ax.axhspan(-.36, .37, color=TRACK, zorder=0)
    ax.axvline(values["stock_gate"], color=GATE, linestyle=(0, (3, 2)), lw=1.45)
    ax.text(.16, 5.7, "+0.10 stock gate", fontsize=9.4, color=GATE, va="center")
    for y, (effect, low, high), (color, marker) in zip(heights, [values["base"], *values["states"], values["pooled"]], styles, strict=True):
        ax.errorbar(effect, y, xerr=[[effect - low], [high - effect]], color=color, fmt=marker,
                    markersize=6.4, markeredgewidth=1., linewidth=1.6, capsize=3.4, zorder=4)
        ax.text(2.31, y, f"{effect:+.2f}", ha="left", va="center", color=color, fontsize=9.2, fontweight="bold")
    ax.set_yticks(heights, labels=labels, fontsize=9.4, color=INK)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlim(0, 2.60)
    ax.set_ylim(-.44, 6.0)
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.set_xlabel("Sham − removal (nats per answer token)", color=INK, fontsize=10.4, labelpad=8)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.axvline(0, color="#B4C2CA", linewidth=.75)
    ax.set_title("A  Stock evidence response", loc="left", pad=12)


def draw_coverage(ax, values):
    ys = (2.50, 1.49, .48)
    stages = ("Scored articles", "Reached common-dose floor", "Matched at all 12 model states")
    for y, count, label, color in zip(ys, values["funnel"], stages, ("#567B90", "#287988", GATE), strict=True):
        ax.barh(y, values["funnel"][0], height=.29, color=TRACK, edgecolor="none")
        ax.barh(y, count, height=.29, color=color, edgecolor="none")
        ax.text(0, y + .27, label, va="bottom", fontsize=9.7, color=INK)
        ax.text(count + 1.3, y, str(count), ha="left", va="center", color=color, fontsize=10.6, fontweight="bold")
    threshold = values["physical_gate"]
    ax.vlines(threshold, .24, .66, color=GATE, linewidth=1.3, linestyles=(0, (3, 2)))
    ax.text(threshold, .09, f"{threshold} required", ha="center", va="top", color=GATE, fontsize=9.3, fontweight="bold")
    ax.set(xlim=(0, 58), ylim=(-.45, 3.15), xticks=[], yticks=[])
    ax.set_title("B  Represented-dose coverage", loc="left", pad=12)
    cells = values["cells"]
    ax.text(0, -.28, f"Of {cells['evaluated']} evaluated cells, {cells['norms_match']} passed norm matching\n"
                     f"and {cells['radials_match']} passed radial matching. {cells['matched']} passed both.",
            va="top", color=MUTED, fontsize=9.1, linespacing=1.34)


def draw(values, output):
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12.3,
             "axes.titlecolor": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
             "axes.spines.left": False, "axes.spines.right": False, "axes.spines.top": False, "axes.spines.bottom": False,
             "pdf.fonttype": 42, "pdf.compression": 6}
    with plt.rc_context(style):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 5.05), gridspec_kw={"width_ratios": [1.38, 1]})
        try:
            fig.subplots_adjust(left=.172, right=.955, bottom=.24, top=.74, wspace=.33)
            fig.text(.058, .938, "Stock evidence response and dose feasibility", fontsize=20.5, color=INK, fontweight="bold", va="top")
            fig.text(.058, .85, "Natural Questions development panel · 52 articles · one frozen base and three fixed matched fits",
                     fontsize=10.4, color=MUTED, va="top")
            draw_effect(left, values)
            draw_coverage(right, values)
            fig.text(.058, .091, "Intervals in A are pointwise 95% whole-article bootstrap intervals for each stock effect.",
                     fontsize=9, color=MUTED, va="top")
            fig.text(.058, .056, "The stock gate passed. The represented-dose gate stopped the donor continuation before it ran.",
                     fontsize=9.3, color=INK, va="top")
            fig.savefig(output.with_suffix(".png"), dpi=250, facecolor="white", metadata={"Software": "KAM research"})
            fig.savefig(output.with_suffix(".pdf"), facecolor="white", metadata={"Title": "Natural Questions stock evidence response",
                        "Author": "KAM research", "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--stock", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    values = extract(pinned_json(args.base, BASE_SHA), pinned_json(args.stock, FIT_SHA))
    if args.output is not None:
        require(not any(args.output.with_suffix(ext).exists() for ext in (".png", ".pdf")), "Use a fresh output prefix")
        draw(values, args.output)
    print(json.dumps(values, sort_keys=True))


if __name__ == "__main__":
    main()
