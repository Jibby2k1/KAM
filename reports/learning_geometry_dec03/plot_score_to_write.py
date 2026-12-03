#!/usr/bin/env python3
"""Render a three-panel manuscript figure from exact public aggregate receipts."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parent
RECEIPT_FILES = {
    "e701": "radial_head_geometry/aggregate.safe.json",
    "e707": "suffix_write_response/assessment.safe.json",
    "e711": "represented_direct_write/assessment.safe.json",
}
PINS = {
    "e701": "9373710a7800034668816e7e6aad3e9715944d87554c4808b12d6489a366cf39",
    "e707": "311e98acfeed372c1408e605d2bb9bdbc2c787ec9f5fca6c953b3ec672810739",
    "e711": "1bd6045a454de900b46adffad2c357c0e47342bd847cd86997009924659e96c1",
}
TEXT = "#202A35"
MUTED = "#495664"
TRACK = "#ECF0F4"
LINE = "#94A1AE"
TEAL = "#006963"
BLUE = "#3C64A6"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def source(receipts, name):
    raw = (receipts / RECEIPT_FILES[name]).read_bytes()
    need(sha256(raw).hexdigest() == PINS[name], f"{name} aggregate SHA-256")
    return json.loads(raw)


def audit(receipt):
    slots = receipt["slots"]
    roster = {(slot["seed"], slot["block"], slot["head"]) for slot in slots}
    expected = {(seed, block, head) for seed in (791513, 791543, 791553)
                for block in (0, 1) for head in range(4)}
    need(len(slots) == 24 and roster == expected and receipt["physical_attested_stock_capture_pristine"] is True,
         "E701 exact audited assessment sites")
    counts = [
        tuple(sum(slot["assessment"][key] for slot in slots if slot["block"] == block)
              for key in ("both_numeric_floors_views", "complete_views", "views"))
        for block in (0, 1)
    ]
    need(counts == [(1022, 3072, 3072), (0, 3072, 3072)], "E701 joint geometry count")
    return [(hit, total) for hit, _, total in counts]


def odd_response(receipt):
    inference = receipt["inference"]
    families = list(receipt["geometry"]["primary_matched_both_world_families_by_seed"].values())
    need(families == [93, 83, 90] and inference["draws_completed"] == 20_000
         and inference["practical_floor_logits"] == .10 and inference["quantiles"] == [1/120, 119/120]
         and inference["seed_specific_valid_denominators"] is True, "E707 matched bootstrap scope")
    rows = []
    for key in ("radial_odd", "gradient_odd", "gradient_minus_radial_odd"):
        result = receipt["primary_fixed_rival_odd_contrasts"][key]
        lo, hi = result["interval"]
        point = result["equal_seed_mean"]
        need(lo <= point <= hi, "E707 point and adjusted interval")
        rows.append((point, lo, hi))
    need(rows[0][1] < 0 < rows[0][2] and rows[1][2] < .10 and rows[2][2] < .10
         and isclose(rows[1][0] - rows[0][0], rows[2][0], abs_tol=1e-14),
         "E707 directional response and practical decision")
    return rows, families, inference["practical_floor_logits"]


def joint_write(receipt):
    keys = ("direct_physical_and_terminal_agreement", "kl_physical_and_terminal_agreement")
    sites = receipt["sites"]
    need([site["seed"] for site in sites] == [791513, 791543, 791553]
         and all(site["all_controls_passed"] for site in sites), "E711 all three authenticated sites")
    by_unit = []
    for total, match in (("both_world_families", "both_world_family_counts"), ("views", "view_counts")):
        count = sum(site["scopes"]["all"][total] for site in sites)
        successes = tuple(sum(site["scopes"]["all"][match][key] for site in sites) for key in keys)
        by_unit.append((*successes, count))
    effect = receipt["inference"]["effects"][keys[0]]
    need(by_unit == [(177, 0, 384), (452, 0, 768)] and effect["direct_rate"] == 177/384
         and effect["kl_refit_rate"] == 0 and effect["difference"] == 177/384,
         "E711 write and 192-logit joint matches")
    return by_unit, effect["difference"], effect["paired_95"]


def setup(axis, panel, title, sub):
    axis.text(-.015, 1.268, panel, transform=axis.transAxes,
              fontsize=11, weight="bold", color=TEXT, ha="left", va="top")
    axis.text(.109, 1.266, title, transform=axis.transAxes,
              fontsize=9.0, weight="bold", color=TEXT, ha="left", va="top")
    axis.text(-.015, 1.122, sub, transform=axis.transAxes,
              fontsize=7.1, color=MUTED, ha="left", va="top", linespacing=1.12)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(LINE)
    axis.spines["bottom"].set_linewidth(.65)
    axis.set_yticks([])
    axis.tick_params(axis="x", width=.65, color=LINE, labelcolor=MUTED, length=2.4, pad=2.2)
    axis.grid(axis="x", linewidth=.6, color=TRACK, zorder=0)
    axis.set_axisbelow(True)


def footer(axis, text):
    axis.text(-.015, -.31, text, transform=axis.transAxes,
              fontsize=6.7, color=MUTED, ha="left", va="top", linespacing=1.2)


def rate_bar(axis, y, hit, total, color, *, height=.18):
    axis.barh(y, 1, height=height, color=TRACK, linewidth=0, zorder=2)
    fraction = hit / total
    if hit:
        axis.barh(y, fraction, height=height, color=color, linewidth=0, zorder=3)
    else:
        axis.scatter(0, y, marker="o", facecolors="white", edgecolors=color,
                     linewidths=.8, s=12, zorder=4, clip_on=False)
    axis.text(fraction + .037, y, f"{hit:,}/{total:,}",
              color=TEXT, fontsize=7.15, va="center", ha="left", zorder=5)


def panel_a(axis, counts):
    setup(axis, "A", "Joint geometry", "E701  ·  Descriptive all-head audit")
    axis.set_xlim(0, 1)
    axis.set_ylim(-.18, 1.6)
    axis.set_xticks([0, .25, .5, .75, 1.])
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_xlabel("Share of head × input views", color=TEXT, labelpad=2)
    for (hit, total), label, y, color in zip(
            counts, ("First block", "Final block"), (1., .31), (TEAL, BLUE), strict=True):
        axis.text(0, y+.195, label, color=TEXT, weight="normal", va="bottom")
        rate_bar(axis, y, hit, total, color, height=.16)
    footer(axis, "Joint floors: KL ≥ 0.001 nats and\nanalytical write ≥ 1% of stock OV RMS.")


def panel_b(axis, rows, families, threshold):
    setup(axis, "B", "Equal-dose response", "E707  ·  Fresh mirrored families")
    axis.set_xlim(-.0125, .123)
    axis.set_ylim(-.05, 3.1)
    axis.set_xticks([0., .05, .10], labels=["0", "0.05", "0.10"])
    axis.set_xlabel("Odd target-margin response (logits)", color=TEXT, labelpad=2)
    axis.axvline(0, color=LINE, lw=.8, zorder=1)
    axis.axvline(threshold, color=MUTED, linestyle=(0, (3, 2)), lw=.82, zorder=1)
    labels = ("Native radial", "Label-assisted gradient", "Gradient − radial")
    for (point, lo, hi), label, y, color, marker in zip(
            rows, labels, (2.31, 1.39, .47), (BLUE, TEAL, TEXT), ("o", "s", "D"), strict=True):
        axis.text(-.0105, y+.24, label, color=TEXT, va="bottom", zorder=5,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": .35})
        axis.errorbar(point, y, xerr=[[point-lo], [hi-point]], markersize=2.2 if marker == "o" else 3.3,
                      fmt=marker, color=color, ecolor=color, capsize=1.5, elinewidth=.9,
                      markeredgewidth=.9, linestyle="none", zorder=4)
        axis.text(max(hi+.0045, .008), y, f"{point:+.4f}", color=color,
                  fontsize=7.15, va="center", zorder=5)
    axis.text(threshold+.0022, 2.86, "+0.10\nfloor", fontsize=6.3, color=MUTED, ha="left", va="top")
    footer(axis, f"Adjusted intervals. Eligible families by\nseed: {families[0]}, {families[1]}, {families[2]} / 128.")


def panel_c(axis, counts, gain, bounds):
    setup(axis, "C", "Write and logit recovery", "E711  ·  Independent FP32 write test")
    axis.set_xlim(0, 1)
    axis.set_ylim(-.065, 2.97)
    axis.set_xticks([0, .25, .5, .75, 1.])
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_xlabel("Share with joint recovery", color=TEXT, labelpad=2)
    for (direct, kl, total), title, top in zip(counts, ("Both worlds", "Single view"), (2.69, 1.27), strict=True):
        axis.text(0, top, title, color=TEXT, weight="bold", va="bottom")
        rate_bar(axis, top-.285, direct, total, TEAL, height=.155)
        rate_bar(axis, top-.69, kl, total, BLUE, height=.155)
    axis.text(.034, 1.69, "Direct dot fit", color=TEAL, fontsize=6.75, va="center")
    axis.text(.51, 1.69, "KL dot refit", color=BLUE, fontsize=6.75, va="center")
    axis.scatter(0, 1.69, marker="s", s=12, color=TEAL, linewidths=0, clip_on=False, zorder=4)
    axis.scatter(.475, 1.69, marker="o", s=12, facecolors="white", edgecolors=BLUE,
                 linewidths=.8, zorder=4)
    footer(axis, f"Paired both-world gain: +{100*gain:.2f} pp\n95% interval [{100*bounds[0]:.2f}, {100*bounds[1]:.2f}] pp.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, default=ROOT.parents[1] / "scripts" / "replay_inputs")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    a = audit(source(args.receipts, "e701"))
    b = odd_response(source(args.receipts, "e707"))
    c = joint_write(source(args.receipts, "e711"))
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.0,
        "pdf.fonttype": 42,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.unicode_minus": True,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.61), width_ratios=(.95, 1.06, 1.06))
    fig.subplots_adjust(left=.027, right=.974, bottom=.285, top=.775, wspace=.19)
    panel_a(axes[0], a)
    panel_b(axes[1], *b)
    panel_c(axes[2], *c)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / "score-to-write-mechanism"
    title = "Score geometry, suffix response, and same-key write recovery"
    fixed_date = datetime(2026, 12, 3, tzinfo=timezone.utc)
    fig.savefig(stem.with_suffix(".pdf"), metadata={
        "Title": title, "CreationDate": fixed_date, "ModDate": fixed_date,
    })
    fig.savefig(stem.with_suffix(".png"), dpi=600, metadata={"Title": title})
    plt.close(fig)


if __name__ == "__main__":
    main()
