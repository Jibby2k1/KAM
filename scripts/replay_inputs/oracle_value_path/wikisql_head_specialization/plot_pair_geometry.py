"""Render the checked scalar example and a sealed WikiSQL stock pair-geometry receipt."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

from reduce_head_geometry import PINS
from select_head_masks import FIT_IDS, HEADS_PER_GROUP, LAYERS, QUERY_HEADS


STUDY = "kam-wikisql-development-projected-pair-geometry-v1"
PAIR_COUNT = QUERY_HEADS * (QUERY_HEADS - HEADS_PER_GROUP) // 2
PAIR_FIELDS = {
    "pair", "head_mean_projected_norm", "sum_head_projected_energy", "mean_projected_pair_norm",
    "descending_combined_norm_rank", "fraction_of_max_combined_norm", "normalized_triangle_deficit",
    "mean_inner_product_lower_bound",
}
HEX = re.compile(r"[a-f0-9]{64}\Z")
JOB = re.compile(r"[1-9][0-9]*\Z")
INK, MUTED, GRID = "#1c2d39", "#4c6272", "#dce7ec"
HEAD_A, HEAD_B = "#076e82", "#a74820"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def close(given, expected):
    return number(given) and math.isclose(given, expected, rel_tol=2e-12, abs_tol=2e-14)


def ratio_matches(value, numerator, denominator):
    if denominator == 0:
        return value is None
    return number(value) and 0 <= value <= 1 and close(value, numerator / denominator)


def unique_object(entries):
    result = dict(entries)
    require(len(result) == len(entries), "safe receipt contains duplicate object fields")
    return result


def read_receipt(path, pin):
    require(path.is_file() and not path.is_symlink() and HEX.fullmatch(pin) is not None,
            "expected one ordinary safe receipt and its independent SHA-256")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "safe receipt differs from its SHA-256 commitment")
    return json.loads(raw, object_pairs_hook=unique_object)


def check_pair(row, max_norm):
    require(type(row) is dict and set(row) == PAIR_FIELDS, "unexpected projected-pair fields")
    pair, singleton = row["pair"], row["head_mean_projected_norm"]
    require(type(pair) is list and len(pair) == 2 and all(type(index) is int for index in pair)
            and 0 <= pair[0] < pair[1] < QUERY_HEADS
            and pair[0] // HEADS_PER_GROUP != pair[1] // HEADS_PER_GROUP,
            "registered pair must use two sorted query heads in distinct KV groups")
    require(type(singleton) is list and len(singleton) == 2
            and all(number(value) and value >= 0 for value in singleton), "invalid mean singleton norms")
    norm, energy = row["mean_projected_pair_norm"], row["sum_head_projected_energy"]
    rank = row["descending_combined_norm_rank"]
    require(number(norm) and 0 <= norm <= max_norm and number(energy) and energy >= 0
            and type(rank) is int and 1 <= rank <= PAIR_COUNT
            and (rank == 1) == (norm == max_norm), "invalid projected norm, energy or competition rank")
    total = sum(singleton)
    require(number(total), "nonfinite summed singleton norm")
    tolerance = 2e-12 * max(total, max_norm, np.finfo(float).tiny)
    require(abs(singleton[0] - singleton[1]) <= norm + tolerance and norm <= total + tolerance
            and math.hypot(*singleton) <= math.sqrt(energy) + tolerance, "pair violates triangle or singleton Jensen bounds")
    require(ratio_matches(row["fraction_of_max_combined_norm"], norm, max_norm)
            and (row["normalized_triangle_deficit"] is None if total == 0
                 else close(row["normalized_triangle_deficit"], 1. - norm / total))
            and close(row["mean_inner_product_lower_bound"], (norm**2 - energy) / 2.),
            "reported projection ratios or lower bound do not match their displayed inputs")


def select(receipt):
    fields = {"study", *PINS, "fit_receipts", "selection_sha256", "candidate_pairs_per_block", "by_fit"}
    require(type(receipt) is dict and set(receipt) == fields and receipt["study"] == STUDY
            and all(receipt[key] == value for key, value in PINS.items())
            and type(receipt["candidate_pairs_per_block"]) is int and receipt["candidate_pairs_per_block"] == PAIR_COUNT
            and type(receipt["selection_sha256"]) is str and HEX.fullmatch(receipt["selection_sha256"]),
            "expected only the stock development pair-geometry receipt")
    fits = tuple(map(str, FIT_IDS))
    require(set(receipt["by_fit"]) == set(receipt["fit_receipts"]) == set(fits),
            "both receipt collections must bind the exact three fixed fits")
    jobs, digests = set(), set()
    fractions, ranks = [], []
    for fit in fits:
        provenance = receipt["fit_receipts"][fit]
        require(set(provenance) == {"job_id", "sha256", "adapter_sha256"}
                and type(provenance["job_id"]) is str and JOB.fullmatch(provenance["job_id"])
                and all(type(provenance[key]) is str and HEX.fullmatch(provenance[key])
                        for key in ("sha256", "adapter_sha256")), "invalid fit receipt commitment")
        jobs.add(provenance["job_id"])
        digests.add(provenance["sha256"])
        blocks = receipt["by_fit"][fit]
        require(type(blocks) is list and len(blocks) == len(LAYERS), "a fit lost some registered blocks")
        fit_fractions, fit_ranks = [], []
        for block, row in zip(LAYERS, blocks, strict=True):
            require(set(row) == {"block", "nominated", "largest_combined_norm"}
                    and type(row["block"]) is int and row["block"] == block, "the four block records changed")
            nominated, best = row["nominated"], row["largest_combined_norm"]
            max_norm = best["mean_projected_pair_norm"]
            require(number(max_norm) and max_norm >= 0, "invalid maximum combined norm")
            for pair in (nominated, best):
                check_pair(pair, max_norm)
            require(nominated["sum_head_projected_energy"] >= best["sum_head_projected_energy"]
                    and (nominated["pair"] != best["pair"] or nominated == best)
                    and (nominated["mean_projected_pair_norm"] < max_norm or best["pair"] <= nominated["pair"]),
                    "nominated energy, pair identity or maximum tie-breaking is inconsistent")
            fit_fractions.append(nominated["fraction_of_max_combined_norm"])
            fit_ranks.append(nominated["descending_combined_norm_rank"])
        fractions.append(fit_fractions)
        ranks.append(fit_ranks)
    require(len(jobs) == len(digests) == len(fits), "the stock fit receipts must be distinct")
    return np.asarray(fractions, dtype=float), np.asarray(ranks, dtype=int)


def draw_example(axis):
    axis.set(xlim=(-2.28, 2.28), ylim=(-.10, 1.76),
             xticks=(-2, -1, 0, 1, 2), yticks=[])
    axis.tick_params(axis="x", length=0, pad=5, labelsize=9, colors=MUTED)
    axis.spines[:].set_visible(False)
    axis.axvline(0, color=GRID, linewidth=1.1, zorder=0)

    def arrow(start, stop, y, color, text):
        axis.add_patch(FancyArrowPatch((start, y), (stop, y), arrowstyle="-|>", mutation_scale=13,
                                       shrinkA=0, shrinkB=0, color=color, linewidth=1.9))
        axis.text((start + stop) / 2, y + .105, text, color=color, ha="center", fontsize=10.4)

    axis.text(-2.23, 1.59, "Energy-selected pair", color=INK, fontweight="bold", fontsize=10)
    axis.text(-2.23, 1.40, "Summed energy 8 · combined norm 0", color=MUTED, fontsize=9.25)
    arrow(0, 2, 1.05, HEAD_A, "+2")
    arrow(0, -2, 1.05, HEAD_B, "−2")
    axis.scatter(0, 1.05, s=26, marker="D", color=INK, edgecolors="white", linewidths=.6, zorder=4)

    axis.text(-2.23, .76, "Lower-energy pair", color=INK, fontweight="bold", fontsize=10)
    axis.text(-2.23, .57, "Summed energy 2 · combined norm 2", color=MUTED, fontsize=9.25)
    arrow(0, 1, .22, HEAD_A, "+1")
    arrow(1, 2, .22, HEAD_B, "+1")
    axis.scatter(2, .22, s=26, marker="D", color=INK, edgecolors="white", linewidths=.6, zorder=4)
    axis.set_xlabel("Signed projected write", labelpad=7, fontsize=9.5, color=INK)


def draw(fractions, ranks, output, receipt_pin):
    style = {"font.family": "DejaVu Sans", "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(9.35, 4.9), facecolor="white")
        left = fig.add_axes((.072, .225, .362, .535))
        right = fig.add_axes((.535, .302, .360, .458))
        color_axis = fig.add_axes((.918, .347, .017, .354))
        fig.text(.060, .946, "Large head writes can combine differently", fontsize=17,
                 fontweight="bold", color=INK, va="top")
        fig.text(.060, .885, "WikiSQL stock development geometry · 48 families · one fit and block per cell",
                 fontsize=9.85, color=MUTED, va="top")
        left.set_title("A   Checked scalar example", loc="left", color=INK, fontsize=11.25,
                       fontweight="bold", pad=10)
        right.set_title("B   Nominated pair relative to maximum", loc="left", color=INK, fontsize=11.25,
                        fontweight="bold", pad=10)
        draw_example(left)

        colormap = matplotlib.colormaps["Blues"].copy()
        colormap.set_bad("#e9eef1")
        mesh = right.imshow(np.ma.masked_invalid(fractions), cmap=colormap, vmin=0., vmax=1.,
                            aspect="auto", interpolation="nearest")
        right.set_xticks(range(len(LAYERS)), LAYERS)
        right.set_yticks(range(len(FIT_IDS)), FIT_IDS)
        right.set_xlabel("Decoder block", labelpad=7, color=INK, fontsize=9.55)
        right.set_ylabel("Fixed fit", labelpad=8, color=INK, fontsize=9.55)
        right.tick_params(length=0, pad=5, labelsize=8.9, colors=MUTED)
        right.spines[:].set_visible(False)
        right.set_xticks(np.arange(.5, len(LAYERS) - 1, 1.), minor=True)
        right.set_yticks(np.arange(.5, len(FIT_IDS) - 1, 1.), minor=True)
        right.grid(which="minor", color="white", linewidth=1.45)
        right.tick_params(which="minor", length=0)
        for (i, j), fraction in np.ndenumerate(fractions):
            color = "white" if fraction >= .67 else INK
            title = f"{fraction:.1%}" if math.isfinite(fraction) else "—"
            right.text(j, i - .11, title, color=color, ha="center", va="center", fontsize=10.35, fontweight="bold")
            right.text(j, i + .16, f"rank {ranks[i, j]}", color=color, ha="center", va="center", fontsize=8.1)
        legend = fig.colorbar(mesh, cax=color_axis, ticks=(0., .5, 1.), format=PercentFormatter(1, decimals=0))
        legend.outline.set_visible(False)
        legend.ax.tick_params(length=0, labelsize=8.1, colors=MUTED, pad=4)

        fig.text(.060, .102, "Cells compare the nominated pair’s mean rowwise norm of the projected sum with the largest in its fit and block.",
                 fontsize=8.65, color=MUTED)
        fig.text(.060, .061, "Ranks compare 448 pairs from distinct KV groups. A dash denotes a zero maximum.",
                 fontsize=8.65, color=MUTED)
        metadata = f"WikiSQL stock pair geometry receipt SHA-256 {receipt_pin}"
        try:
            fig.savefig(output.with_suffix(".png"), dpi=300, metadata={"Description": metadata})
            fig.savefig(output.with_suffix(".pdf"), metadata={"Title": "WikiSQL projected pair geometry",
                        "Subject": metadata, "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    draw(*select(read_receipt(args.receipt, args.receipt_sha256)), args.output, args.receipt_sha256)


if __name__ == "__main__":
    main()
