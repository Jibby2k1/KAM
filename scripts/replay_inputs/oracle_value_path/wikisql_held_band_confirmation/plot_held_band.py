"""Plot the registered WikiSQL layer-band replication from both exact public receipts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
HELD_PIN = "2a03ba8b62edc0c967edd1e4e545ba52253b4fab5303b87265acbd5e7ff50fef"
DEV_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
PROTOCOL_PIN = "8c669c52e9132d3966d2065a4ecddc861835b339d1bcadff83974b38a41247bb"
SEEDS, FAMILIES, BAND = (731201, 731211, 731221), 48, "9-16"
DENOMINATOR = FAMILIES * len(SEEDS)
ARMS = (
    ("native_stock", "Stock"),
    (BAND + ".cut_band", "Cut band"),
    (BAND + ".rotated_band_cut", "Rotated cut"),
    (BAND + ".retain_band", "Retain band"),
    (BAND + ".rotated_band_add_back", "Rotated add-back"),
)
CONTRASTS = (
    ("cut", "rotated_cut_minus_cut", "Rotated cut − cut"),
    ("retention", "retain_minus_rotated_add_back", "Retain − rotated add-back"),
)
INK, MUTED, GRID = "#202e3b", "#4d5b68", "#dce5eb"
DEV_EDGE, DEV_FILL, HELD = "#52687c", "#e2eaf0", "#086e69"


def pinned(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Unexpected bytes for the frozen receipt {path.name}")
    return json.loads(raw)


def strict_counts(data):
    result = []
    for arm, _ in ARMS:
        row = data["scores"][arm]["strict_both_worlds_both_orders"]
        seeds = row["correct_by_seed"]
        if (row["denominator"] != DENOMINATOR or row["denominator_per_seed"] != FAMILIES
                or len(seeds) != len(SEEDS) or any(type(n) is not int or not 0 <= n <= FAMILIES for n in seeds)
                or sum(seeds) != row["correct"]):
            raise ValueError("Strict correctness denominators or fixed-fit sums do not agree")
        result.append(row["correct"])
    return result


def interval(row):
    estimate = row["mean"]
    low, high = row["simultaneous_95_interval"]
    if not all(map(isfinite, (low, estimate, high))) or not 0 < low <= estimate <= high:
        raise ValueError("The simultaneous interval is invalid or does not pass")
    return low, estimate, high


def read(held_path, development_path):
    held, development = pinned(held_path, HELD_PIN), pinned(development_path, DEV_PIN)
    protocol_sha = sha256((HERE / "CONFIRMATION_PROTOCOL.md").read_bytes()).hexdigest()
    if (held["study"] != "kam-wikisql-held-band-confirmation-owner-grade-v1"
            or development["study"] != "kam-wikisql-development-flash-layer-band-owner-grade-v1"
            or held["nominee"] != BAND or development["eligible_bands"] != [BAND] or development["nominee"] != BAND
            or held["development_nomination_sha256"] != DEV_PIN
            or held["confirmation_protocol_sha256"] != PROTOCOL_PIN or protocol_sha != PROTOCOL_PIN
            or held["decision"] != "held_band_pass"
            or development["decision"] != "one_band_nominated"
            or held["paired_families"] != FAMILIES or development["sources_paired"] != FAMILIES
            or tuple(held["fixed_seeds"]) != SEEDS or tuple(development["fixed_seeds"]) != SEEDS
            or held["band"]["near_stock"]["claim_authorized"] is not False):
        raise ValueError("Unexpected WikiSQL replication study, cohort, or gate")
    development_effects, held_effects = [], []
    for dev_key, held_key, _ in CONTRASTS:
        development_effects.append(interval(development["bands"][BAND][dev_key]["factual_changed"]))
        held_effects.append(interval(held["band"]["primary"][held_key]["factual_changed"]))
    counts = (strict_counts(development), strict_counts(held))
    near_stock = held["band"]["retain_minus_stock"]["strict_both_worlds_both_orders_change"]
    if abs((counts[1][3] - counts[1][0]) / DENOMINATOR - near_stock["mean"]) > 1e-13:
        raise ValueError("Held strict counts and the paired near-stock result differ")
    return counts, (development_effects, held_effects), near_stock


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    ax.tick_params(axis="both", length=0, labelsize=9, pad=6, colors=MUTED)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def plot(counts, effects, near_stock, output):
    style = {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.55, 5.7), facecolor="white",
                                         gridspec_kw={"height_ratios": [1.52, 1]})
        fig.subplots_adjust(left=.270, right=.950, bottom=.203, top=.751, hspace=.67)
        fig.text(.062, .956, "Evidence-read effects replicate on independent WikiSQL",
                 fontsize=15.1, fontweight="bold", va="top", color=INK)
        fig.text(.062, .900, "Decoder blocks 9–16 · 48 families × 3 fixed fits per cohort",
                 fontsize=10, color=MUTED, va="top")
        fig.legend(handles=[Patch(facecolor=DEV_FILL, edgecolor=DEV_EDGE, label="Development selection"),
                            Patch(facecolor=HELD, label="Prospective official test")],
                   loc="upper left", bbox_to_anchor=(.060, .858), borderaxespad=0,
                   fontsize=9.1, ncol=2, frameon=False, labelcolor=INK)

        style_axis(top)
        top.set_title("A   Strict joint accuracy", loc="left", fontsize=11.3, color=INK, weight="bold", pad=9)
        top.set_xlim(0, DENOMINATOR)
        top.set_ylim(4.52, -.55)
        top.set_xticks(range(0, DENOMINATOR + 1, FAMILIES))
        top.set_yticks(range(len(ARMS)), [label for _, label in ARMS])
        for i, (dev, held) in enumerate(zip(*counts, strict=True)):
            top.barh(i - .16, dev, height=.24, color=DEV_FILL, edgecolor=DEV_EDGE, linewidth=.8)
            top.barh(i + .16, held, height=.24, color=HELD, linewidth=0)
            top.text(dev + 2.0, i - .16, str(dev), va="center", fontsize=8.6, color=DEV_EDGE)
            top.text(held + 2.0, i + .16, str(held), va="center", fontsize=8.6, color=HELD, weight="bold")
        top.set_xlabel("Correct family–fit pairs (of 144)", labelpad=4, color=INK)

        style_axis(bottom)
        bottom.set_title("B   Primary logit contrasts", loc="left", fontsize=11.3, color=INK, weight="bold", pad=9)
        bottom.set_xlim(0, 2.39)
        bottom.set_ylim(1.52, -.51)
        bottom.set_xticks((0, .5, 1, 1.5, 2))
        bottom.set_yticks(range(len(CONTRASTS)), [label for _, _, label in CONTRASTS])
        bottom.axvline(.2, color=MUTED, lw=.9, linestyle="--", zorder=1)
        for values, dy, color, marker, fill in ((effects[0], -.14, DEV_EDGE, "o", "white"),
                                               (effects[1], .14, HELD, "D", HELD)):
            for i, (lo, value, hi) in enumerate(values):
                bottom.errorbar(value, i + dy, xerr=[[value - lo], [hi - value]], fmt=marker, capsize=3.2,
                                color=color, elinewidth=1.45, markersize=5.2, markerfacecolor=fill,
                                markeredgecolor=color, markeredgewidth=1.25)
        bottom.set_xlabel("Gold-oriented margin difference (logits)", labelpad=7, color=INK)

        gap = near_stock["mean"] * 100
        fig.text(.062, .085, "Strict accuracy requires the factual and changed worlds in both answer orders.",
                 fontsize=8.5, va="bottom", color=MUTED)
        fig.text(.062, .060, "Whiskers are simultaneous 95% intervals. Dashed line marks the +0.20-logit floor.",
                 fontsize=8.5, va="bottom", color=MUTED)
        fig.text(.062, .032, f"Held retention is {abs(gap):.1f} percentage points below stock and misses the near-stock criterion.",
                 fontsize=8.5, va="bottom", color=INK, weight="bold")

        metadata = f"Development SHA-256 {DEV_PIN}; held SHA-256 {HELD_PIN}"
        fig.savefig(output.with_suffix(".png"), dpi=300, facecolor="white", metadata={"Description": metadata})
        fig.savefig(output.with_suffix(".pdf"), facecolor="white",
                    metadata={"Title": "WikiSQL held layer-band replication", "Subject": metadata,
                              "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=HERE.parents[3] / "docs/demo/media/wikisql-held-layer-band")
    args = parser.parse_args()
    plot(*read(args.held, args.development), args.output)


if __name__ == "__main__":
    main()
