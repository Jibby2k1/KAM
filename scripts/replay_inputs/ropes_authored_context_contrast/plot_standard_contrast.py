"""Render the full-population results from an authenticated ROPES v2 grade."""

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
from matplotlib.ticker import MaxNLocator, PercentFormatter

from grade_standard_contrast import BATCH_AMENDMENT_PIN, FROZEN_SOURCE_PIN, PROTOCOL_PIN, SEEDS, STUDY


INK, MUTED, GRID = "#1b2d3b", "#4e6270", "#dfe8ed"
READERS = (
    ("0-untouched-pretrained", "Untouched Llama", "#5d6a77", None),
    ("dot_three_fit_pooled", "Dot adapter", "#315d98", "dot"),
    ("kam_three_fit_pooled", "KAM adapter", "#087669", "kam"),
)
LEVELS = (
    ("original_em_percent", "Original", "o", False),
    ("edited_em_percent", "Edited", "s", True),
    ("author_consistency_percent", "Both correct", "D", True),
)
CONTRASTS = (
    ("original_em", "Original", "#315d98", "o"),
    ("edited_em", "Edited", "#087669", "s"),
    ("edited_minus_original_em_gain", "Edited gain − original gain", "#98471f", "D"),
)


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def same_point(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-10)


def all_pair_levels(record):
    scope = record["all_author_pairs"]
    values = tuple(scope[field] for field, *_ in LEVELS)
    require(scope["pairs"] == 974 and all(numeric(value) and 0 <= value <= 100 for value in values)
            and values[2] <= min(values[:2]) + 1e-10,
            "the model's full author levels or both-correct denominator changed")
    return values


def selection(receipt):
    require(receipt["study"] == STUDY and receipt["status"] == "complete"
            and receipt["protocol_sha256"] == PROTOCOL_PIN and receipt["batch_amendment_sha256"] == BATCH_AMENDMENT_PIN
            and receipt["source_receipt_sha256"] == FROZEN_SOURCE_PIN
            and receipt["all_author_pairs"] == 974 and receipt["source_components"] == 97
            and receipt["history_connected_pairs"] == 820 and receipt["outside_history_pairs"] == 154
            and tuple(receipt["fixed_seeds"]) == SEEDS and receipt["prediction_rows_per_reader"] == 1948
            and receipt["all_seven_native_readers_authenticated_before_gold"] is True
            and receipt["author_and_independent_per_item_and_paired_metrics_agree"] is True
            and receipt["includes_no_raw_predictions_labels_or_ids"] is True
            and receipt["bootstrap"]["draws"] == 8192
            and receipt["bootstrap"]["paired_checkpoint_fits_and_complete_components"] is True
            and receipt["bootstrap"]["row_weighted"] is True
            and receipt["physical_batch_geometry"] == {"physical_batch_size": 8, "physical_batches": 244,
                "scored_rows": 1948, "scored_tail_rows": 4, "tail_native_duplicates_exact_in_all_seven_fits": True},
            "expected the exact repaired-batch, full-population safe grade")
    results = receipt["results"]
    models = results["models"]
    level_values, by_fit = [], {}
    for key, _, _, arm in READERS:
        shown = all_pair_levels(models[key])
        if arm is not None:
            fits = [all_pair_levels(models[f"{seed}-lower_lr_kl05-{arm}"]) for seed in SEEDS]
            require(all(same_point(value, fmean(fit_column))
                        for value, fit_column in zip(shown, zip(*fits, strict=True), strict=True)),
                    "a displayed rate does not equal its three fixed fit rates")
            by_fit[arm] = fits
        level_values.append(shown)
    differences = []
    for kam, dot in zip(by_fit["kam"], by_fit["dot"], strict=True):
        original, edited = kam[0] - dot[0], kam[1] - dot[1]
        differences.append((original, edited, edited - original))
    effects = []
    for index, (key, _, _, _) in enumerate(CONTRASTS):
        row = results["paired_full_population"][key]
        low, high = row["crossed_paired_seed_and_component_95_pp"]
        point, per_seed = row["kam_minus_dot_pp"], row["per_seed_pp"]
        selected = [fit[index] for fit in differences]
        require(all(map(numeric, (low, high, point))) and low <= high
                and set(per_seed) == set(map(str, SEEDS))
                and all(numeric(per_seed[str(seed)]) and same_point(per_seed[str(seed)], fit)
                        for seed, fit in zip(SEEDS, selected, strict=True))
                and same_point(point, fmean(selected)), "paired effect is inconsistent with the fixed fit levels")
        effects.append((low, point, high))
    return level_values, effects


def draw_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.75)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, labelsize=9.3, pad=6, colors=MUTED)


def signed(value):
    # Display rounded zero once, regardless of the sign of sub-rounding noise.
    return f"{(0. if abs(value) < .005 else value):+.2f}".replace("-", "−")


def draw(levels, effects, output, receipt_pin):
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (a, b) = plt.subplots(2, 1, figsize=(8.65, 5.95), facecolor="white")
        fig.subplots_adjust(left=.242, right=.741, top=.751, bottom=.218, hspace=.62)
        fig.text(.053, .948, "ROPES short answers before and after author edits",
                 fontsize=16.6, color=INK, fontweight="bold", va="top")
        fig.text(.053, .898, "974 author pairs · 97 source components · full published contrast set",
                 fontsize=9.8, color=MUTED, va="top")
        fig.legend(handles=[
            Line2D([], [], marker=marker, linestyle="None", color=MUTED, markerfacecolor=MUTED if filled else "white",
                   markersize=5.9, label=label)
            for _, label, marker, filled in LEVELS
        ], loc="upper left", bbox_to_anchor=(.048, .862), frameon=False, ncols=3, labelcolor=MUTED,
            fontsize=8.9, borderaxespad=0, columnspacing=1.5, handletextpad=.45)

        draw_axis(a)
        a.set_title("A   Exact match and pair consistency", loc="left", fontsize=11.7, fontweight="bold", color=INK, pad=10)
        a.set(xlim=(-2, 102), ylim=(2.5, -.5), xticks=(0, 25, 50, 75, 100),
              yticks=range(len(READERS)), yticklabels=[item[1] for item in READERS])
        a.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        rate_columns = (1.075, 1.21, 1.38)
        for x, (_, label, _, _) in zip(rate_columns, LEVELS, strict=True):
            a.text(x, 1.065, label, transform=a.transAxes, color=MUTED, fontsize=8.2, ha="center", va="bottom")
        for row, ((_, _, color, _), values) in enumerate(zip(READERS, levels, strict=True)):
            ys = (row - .150, row + .025, row + .253)
            a.plot(values[:2], ys[:2], color=color, linewidth=1.15, alpha=.56, zorder=1)
            for value, y, (_, _, marker, filled), table_x in zip(values, ys, LEVELS, rate_columns, strict=True):
                a.scatter(value, y, s=30, edgecolors=color, marker=marker,
                          facecolors=color if filled else "white", linewidths=1.35, zorder=3)
                a.text(table_x, row, f"{value:.1f}%", transform=a.get_yaxis_transform(), color=color,
                       fontsize=9.6, ha="center", va="center", fontweight="bold")

        draw_axis(b)
        b.set_title("B   Paired KAM − dot exact match", loc="left", fontsize=11.7, fontweight="bold", color=INK, pad=10)
        minimum = min(0., *(min(low, point) for low, point, _ in effects))
        maximum = max(0., *(max(high, point) for _, point, high in effects))
        pad = max(1.25, .085 * (maximum - minimum))
        b.set(xlim=(minimum - pad, maximum + pad), ylim=(2.5, -.5),
              yticks=range(len(CONTRASTS)), yticklabels=[item[1] for item in CONTRASTS])
        b.xaxis.set_major_locator(MaxNLocator(nbins=5))
        b.axvline(0, color=MUTED, linewidth=.95, linestyle="--", zorder=1)
        b.text(1.045, 1.065, "Gain [95% interval]", transform=b.transAxes,
               color=MUTED, fontsize=8.4, va="bottom")
        for row, ((_, _, color, marker), (low, point, high)) in enumerate(zip(CONTRASTS, effects, strict=True)):
            b.hlines(row, low, high, color=color, linewidth=1.55, zorder=2)
            b.vlines((low, high), row - .078, row + .078, color=color, linewidth=1.15, zorder=2)
            b.scatter(point, row, color=color, marker=marker, s=32, zorder=3)
            b.text(1.045, row, f"{signed(point)} [{signed(low)}, {signed(high)}]",
                   transform=b.get_yaxis_transform(), color=color, fontsize=9.0, va="center")
        b.set_xlabel("Difference in percentage points", labelpad=8, fontsize=9.7, color=INK)

        fig.text(.053, .103, "Each author pair contains an original and an edited item. Both correct requires exact match on both sides.",
                 fontsize=8.7, color=MUTED)
        fig.text(.053, .071, "Adapter rates average three fixed fits. Untouched Llama uses one checkpoint.",
                 fontsize=8.7, color=MUTED)
        fig.text(.053, .039, "Intervals resample complete source components and matched fit pairs. The full set includes 820 history-connected pairs.",
                 fontsize=8.55, color=MUTED)
        subject = f"ROPES authored contrasts safe grade SHA-256 {receipt_pin}"
        try:
            fig.savefig(output.with_suffix(".png"), dpi=300, metadata={"Description": subject})
            fig.savefig(output.with_suffix(".pdf"), metadata={"Title": "ROPES author contrasts", "Subject": subject,
                                                              "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.receipt.read_bytes()
    require(sha256(raw).hexdigest() == args.receipt_sha256, "the safe grade failed its SHA-256 commitment")
    draw(*selection(json.loads(raw)), args.output, args.receipt_sha256)


if __name__ == "__main__":
    main()
