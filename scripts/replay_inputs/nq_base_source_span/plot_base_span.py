"""Render the verified untouched-Llama witness-span confirmation aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


AGGREGATE = "f378a351c981881dcff11c3ad484778917ba7f2e0bd46e35afa6db5ddc83d6ec"
PROSPECT = "e4dc35e12f49a6a1ac674ed0382c1a2ab8cceca9348272914d848a7c9a50d9c4"
FRESH_PROTOCOL = "c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98"
PREDECESSOR = "fe7f10c8e99c2923239b21c9b30ac47a8f9bd8002950315bbd3a820309bad2fd"
BANDS = ("2k-4k", "4k-8k")
FITS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
ESTIMANDS = tuple(f"{family}:{effect}" for family in ("base", *ARMS) for effect in ("W", "D"))
THRESHOLDS = {"arm_specificity": .05, "base_stock": .1, "base_witness": .1, "equivalence_halfwidth": .05}
INK, MID, GRID = "#183044", "#486073", "#DCE5EC"
BASE, LINEAR, SILU = "#167569", "#176088", "#AD591C"
TITLE = "Untouched Llama transports evidence"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    return isclose(x, y, rel_tol=0, abs_tol=2e-14)


def summarize(path, pin):
    raw = path.read_bytes()
    require(pin == AGGREGATE and sha256(raw).hexdigest() == pin, "safe base aggregate SHA-256 differs")
    payload = json.loads(raw)
    require(payload["study"] == "kam-nq-frozen-base-source-span-result-v1"
            and payload["protocol_sha256"] == FRESH_PROTOCOL and payload["base_prospect_sha256"] == PROSPECT
            and payload["fresh_predecessor_result_sha256"] == PREDECESSOR
            and payload["same_frozen_case_order_and_geometry"] is True and payload["sealed_tapes_before_decoding"] is True
            and payload["per_article_rows_exported"] is False and payload["fitted_checkpoints_rerun"] is False,
            "the base confirmation and predecessor commitments differ")
    e = payload["base_execution"]
    require(e["adapter_checkpoints_loaded"] == e["adapter_modules_installed"] == 0 and e["native_block_index"] == 15
            and e["articles"] == 96 and e["articles_by_width"] == dict.fromkeys(BANDS, 48)
            and e["embedding_union_full_likelihood_checks"] == 192 and e["unselected_rows_exact"] is True,
            "untouched-native execution or registered fixture differs")
    result = payload["analysis"]
    require(result["study"] == "kam-nq-pretrained-span-paired-estimator-v1"
            and result["articles"] == 96 and result["base_measurements_per_article"] == 1
            and result["fitted_age"] == 256 and tuple(result["fitted_arms"]) == ARMS
            and tuple(result["fitted_fit_seeds"]) == FITS
            and result["by_width_count"] == dict.fromkeys(BANDS, 48) and result["thresholds"] == THRESHOLDS
            and result["bootstrap"] == {"article_draws_per_band": 48, "bands_in_rng_order": list(BANDS),
                                       "base_and_six_fitted_states_paired": True, "draws": 20000, "generator": "PCG64",
                                       "seed": 901303, "unit": "whole_article"}
            and result["scope"]["primary_cut"] == "post_block16"
            and result["scope"]["article_role"] == "reused_after_effect_based_predecessor_trigger"
            and result["scope"]["selective_coverage_after_trigger_asserted"] is False
            and result["scope"]["free_generation_scored"] is False
            and result["units"] == "teacher_forced_nats_per_answer_token", "fixed scoring scope differs")
    family = result["primary"]
    radius = family["common_radius"]
    estimates = family["estimates"]
    require(tuple(family["family"]) == ESTIMANDS and set(estimates) == set(ESTIMANDS)
            and isfinite(radius) and radius > 0
            and family["method"] == "max_abs_centered_paired_width_stratified_article_bootstrap",
            "six simultaneous estimands are required")
    for key, row in estimates.items():
        amount = row["mean"]
        lower, upper = row["simultaneous_ci95"]
        by_width = row["by_width"]
        require(all(isfinite(value) for value in (amount, lower, upper))
                and close(amount - radius, lower) and close(amount + radius, upper)
                and set(by_width) == set(BANDS) and close(mean(by_width.values()), amount),
                "point, common width or article-stratified arithmetic does not reproduce")
        if not key.startswith("base:"):
            require(set(row["by_fit"]) == {str(seed) for seed in FITS}
                    and close(mean(row["by_fit"].values()), amount), "fitted contrast weights differ")

    stock = result["descriptive"]["base"]["stock_sham_minus_removed"]
    witness, specificity = (estimates[f"base:{effect}"] for effect in ("W", "D"))
    stock_pass = all(v > 0 for v in stock["by_width"].values()) and stock["mean"] >= .10 and stock["pointwise_ci95"][0] > 0
    witness_pass = (witness["mean"] >= .10 and witness["simultaneous_ci95"][0] > 0
                    and all(v > 0 for v in witness["by_width"].values()))
    specificity_pass = specificity["simultaneous_ci95"][0] > 0 and all(v > 0 for v in specificity["by_width"].values())
    decision = result["decision"]
    require(decision["base"] == {"stock_gate_passed": stock_pass, "witness_gate_passed": witness_pass,
                                 "specificity_gate_passed": specificity_pass,
                                 "sufficiency_supported": stock_pass and witness_pass and specificity_pass}
            and decision["base"]["sufficiency_supported"] is True, "published sufficiency decision disagrees")
    for arm in ARMS:
        w, d = estimates[f"{arm}:W"], estimates[f"{arm}:D"]
        fit_positive = {effect: all(v > 0 for v in row["by_fit"].values()) for effect, row in zip(("W", "D"), (w, d), strict=True)}
        fit_negative = {effect: all(v < 0 for v in row["by_fit"].values()) for effect, row in zip(("W", "D"), (w, d), strict=True)}
        inc = d["mean"] >= .05 and all(row["simultaneous_ci95"][0] > 0 for row in (w, d)) and all(fit_positive.values())
        atten = d["mean"] <= -.05 and all(row["simultaneous_ci95"][1] < 0 for row in (w, d)) and all(fit_negative.values())
        equiv = all(-.05 < row["simultaneous_ci95"][0] and row["simultaneous_ci95"][1] < .05 for row in (w, d))
        contains_target = d["simultaneous_ci95"][0] <= .05 <= d["simultaneous_ci95"][1]
        prior = decision["fitted_arms"][arm]
        require(prior["positive_in_each_fit_by_contrast"] == fit_positive
                and prior["negative_in_each_fit_by_contrast"] == fit_negative
                and prior["net_increment_supported"] is inc and prior["net_attenuation_supported"] is atten
                and prior["practically_equivalent"] is equiv and prior["specificity_interval_includes_positive_target"] is contains_target
                and not (inc or atten or equiv) and contains_target
                and prior["classification"] == "practical_gain_unresolved", "fitted contrast decision disagrees")
    return estimates, stock


def clean_axis(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.tick_params(length=0, pad=6, labelsize=9.5, colors=MID)


def draw_rows(ax, rows, estimates):
    for idx, (key, _, color, marker) in enumerate(rows):
        row = estimates[key]
        lo, hi = row["simultaneous_ci95"]
        ax.hlines(idx, lo, hi, linewidth=1.8, color=color)
        ax.vlines((lo, hi), idx - .07, idx + .07, linewidth=1.25, color=color)
        ax.plot(row["mean"], idx, marker=marker, color=color, markerfacecolor=color if marker == "o" else "white",
                markeredgewidth=1.25, markersize=6.8, linestyle="none", zorder=3)
    ax.set_yticks(range(len(rows)), [label for _, label, _, _ in rows], color=MID)


def make_figure(estimates, stock):
    fig, (base_ax, fit_ax) = plt.subplots(2, 1, figsize=(7.65, 7.05),
                                          gridspec_kw={"height_ratios": (.8, 1.3)})
    fig.subplots_adjust(left=.32, right=.95, top=.805, bottom=.18, hspace=.67)
    fig.text(.07, .966, TITLE, color=INK, fontsize=19.5, weight="bold", va="top")
    fig.text(.07, .919, "Natural Questions  ·  Same source-span splice after block 16",
             color=MID, fontsize=10.7, va="top")
    fig.text(.07, .88, "Points and 95% simultaneous intervals in nats per answer token.",
             color=MID, fontsize=9.5, va="top")

    base_ax.set_title("A   Transport in the pretrained reader", loc="left", pad=13, color=INK,
                      fontsize=11.7, weight="bold")
    clean_axis(base_ax)
    base_ax.set_xlim(-.04, 1.13)
    base_ax.set_ylim(1.55, -.62)
    base_ax.xaxis.set_major_locator(MultipleLocator(.2))
    base_ax.axvline(0, color="#718695", linewidth=1.05)
    base_ax.vlines(.10, -.43, .31, color="#568D83", linewidth=1.15, linestyles="dashed")
    base_ax.text(.12, -.28, "+0.10 witness gate", color=MID, fontsize=8.6, va="center")
    draw_rows(base_ax, [("base:W", "Witness transport", BASE, "o"),
                        ("base:D", "Witness − editorial", BASE, "D")], estimates)

    fit_ax.set_title("B   Fitted update-256 models minus base", loc="left", pad=13, color=INK,
                     fontsize=11.7, weight="bold")
    clean_axis(fit_ax)
    fit_ax.set_xlim(-.263, .195)
    fit_ax.set_ylim(3.81, -.84)
    fit_ax.xaxis.set_major_locator(MultipleLocator(.1))
    fit_ax.axvspan(-.05, .05, color="#E7F2F1", zorder=0)
    fit_ax.axvline(0, color="#718695", linewidth=1.05)
    for limit in (-.05, .05):
        fit_ax.axvline(limit, color="#67928F", linewidth=.8, linestyle="--")
    fit_ax.text(0, -.68, "±0.05 equivalence band", color=MID, fontsize=8.5, va="center", ha="center")
    draw_rows(fit_ax, [("top4-linear:W", "Linear  ·  witness", LINEAR, "o"),
                       ("top4-linear:D", "Linear  ·  witness − editorial", LINEAR, "D"),
                       ("top4-silu:W", "SiLU  ·  witness", SILU, "o"),
                       ("top4-silu:D", "SiLU  ·  witness − editorial", SILU, "D")], estimates)
    fit_ax.set_xlabel("Fitted minus base (nats per answer token)", color=MID, fontsize=9.7, labelpad=7)

    fig.add_artist(Line2D([.07, .95], [.103, .103], color=GRID, linewidth=.9, transform=fig.transFigure))
    fig.text(.07, .081, "96 matched articles. One base measurement per article, paired with three fixed fits per arm.",
             color=MID, fontsize=8.25, va="center")
    fig.text(.07, .060, f"Base stock removal response: {stock['mean']:+.2f} nats per token, pointwise gate passed.",
             color=MID, fontsize=8.25, va="center")
    fig.text(.07, .039, "Fitted increments, attenuation, and equivalence remain unresolved.",
             color=MID, fontsize=8.25, va="center")
    fig.text(.07, .018, "Secondary analysis of the same confirmation role after the registered trigger.",
             color=MID, fontsize=8.25, va="center")
    return fig


def render(estimates, stock, out):
    provenance = f"Verified aggregate SHA-256 {AGGREGATE}"
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                                "figure.facecolor": "white", "savefig.facecolor": "white"}):
        fig = make_figure(estimates, stock)
        fig.savefig(out.with_suffix(".png"), dpi=300, metadata={"Title": TITLE, "Description": provenance})
        fig.savefig(out.with_suffix(".pdf"), metadata={"Title": TITLE, "Subject": provenance,
                                                       "CreationDate": None, "ModDate": None,
                                                       "Creator": "KAM research figures"})
        plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    estimates, stock = summarize(args.input, args.sha256)
    render(estimates, stock, args.output)


if __name__ == "__main__":
    main()
