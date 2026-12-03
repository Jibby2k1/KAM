"""Render the pinned aggregate-only ConditionalQA transfer and capacity figure."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator


HERE = Path(__file__).resolve().parent
PINS = {
    "calibration.safe.json": "a18748ffdcdd76c2c9b7eae4b238616a048588ec750e06156b7f07b3a04ced6f",
    "aggregate.safe.json": "7dfdbd16f8ca4f8eecbb862a6117ffc150380022715f047821b52a466724f740",
    "capacity.safe.json": "95492dbc8f790e29100b69580fad995abf53dee025bcb9ad20cf2355669c422e",
}
HISTORICAL = ("zero", "ordinary", "directional", "swapped", "directional_svd16")
METRICS = ("direction", "raw_strict", "raw_strict_and_both_complete_at_5")
CAPACITY_SCALE = ("Full residual", "Rank ≤64", "Rank ≤16")
INK, SECONDARY, GRID = "#182535", "#4F6070", "#d7e0e9"
COLORS = ("#687782", "#13735c", "#286a98", "#a8572d")


def read(directory):
    values = {}
    for filename, pin in PINS.items():
        raw = (directory / filename).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f"Unexpected aggregate receipt digest for {filename}")
        values[filename] = json.loads(raw)
    return values


def details(receipts):
    cal, grade, cap = (receipts[name] for name in PINS)
    result, fitted = grade["aggregate"], cap["result"]
    n = result["pairs"]
    if (n != 401 or fitted["pairs"] != n or cal["selected_dense_weight"] != 0.50
            or grade["calibration_sha256"] != PINS["calibration.safe.json"]
            or grade["rank_sha256"] != cap["e580_rank_sha256"]
            or cap["e581_aggregate_sha256"] != PINS["aggregate.safe.json"]
            or not cap["all_target_labels_used_after_sealed_predictive_grade"]
            or result["overall_practical_transfer_gate_passed"]):
        raise ValueError("Unexpected receipt lineage or registered decision")

    def original_count(arm, metric):
        rate = result["arms"][arm][metric]
        count = round(rate * n)
        if float(Fraction(count, n)) != rate:
            raise ValueError("Pair rate does not reconstruct an exact pair count")
        return count

    comparisons = [rec for rec in result["paired_comparisons"] if rec["metric"] == "direction"]
    if [rec["comparator"] for rec in comparisons] != ["ordinary", "swapped"]:
        raise ValueError("Unexpected paired contrast order")
    for rec in comparisons:
        diff = original_count("directional", "direction") - original_count(rec["comparator"], "direction")
        if Fraction(*rec["exact_estimate"]) != Fraction(diff, n) or rec["interval_95"][1] >= 0.05:
            raise ValueError("Unexpected exact paired effect or scope")
    best = [max(original_count(arm, metric) for arm in HISTORICAL) for metric in METRICS]
    raw = fitted["proposals"]["raw_endpoint"]
    series = (raw["full"], raw["truncations"]["64"], raw["truncations"]["16"])
    counts = [best] + [[row["positive_counts"][metric] for metric in METRICS] for row in series]
    if not all(row["status"] == "exact_full_roster_certificate" and row["pairs"] == n for row in series):
        raise ValueError("Figure requires complete exact certificate rows")
    eligible = result["strata"]["both_supports_individually_fit_at_five"]["pairs"]
    if not all(row["both_support_sets_fit_at_5"] == eligible and
               row["positive_counts"][METRICS[-1]] <= eligible for row in series):
        raise ValueError("Support cardinality allowance mismatch")
    return n, comparisons, counts, eligible


def format_pp(value):
    if value == 0:
        return "0.00"
    return f"{value:+.2f}".replace("-", "−")


def plot(receipts, output):
    n, comparisons, counts, eligible = details(receipts)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.titlesize": 14,
        "xtick.color": SECONDARY, "ytick.color": SECONDARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "figure.facecolor": "white",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [0.90, 1.22]})
    fig.subplots_adjust(left=.106, right=.982, bottom=.21, top=.71, wspace=.29)
    fig.text(.105, .944, "ConditionalQA frozen transfer and exact capacity",
             fontsize=23, fontweight="bold", va="top")
    fig.text(.107, .862, "401 project-held source components  ·  frozen E5 features  ·  all original bank occurrences",
             fontsize=11, color=SECONDARY, va="top")

    left.set_title("A   Frozen pair-direction effect", loc="left", pad=30)
    left.text(0, 1.035, "Directional checkpoint minus each matched checkpoint",
              transform=left.transAxes, fontsize=9.2, color=SECONDARY)
    left.axvline(0, color="#78889a", linewidth=1.1, zorder=0)
    left.axvline(5, color="#a94d2d", linewidth=1.3, linestyle=(0, (4, 3)), zorder=0)
    paper = {"facecolor": "white", "edgecolor": "none", "pad": 1.25}
    left.text(5, 1.97, "+5 pp gate", color="#933c27", fontsize=9.2, ha="center", va="bottom", bbox=paper)
    for level, rec in zip((1.38, .50), comparisons):
        point = rec["estimate"] * 100
        low, high = (x * 100 for x in rec["interval_95"])
        left.errorbar(point, level, xerr=[[point - low], [high - point]],
                      fmt="o", markersize=7, markeredgewidth=0, capsize=4,
                      color="#1d5e8e", elinewidth=2.0, capthick=1.3, zorder=3)
        note = f"{format_pp(point)}  [{format_pp(low)}, {format_pp(high)}]"
        left.text(-2.32, level - .24, note, fontsize=9.2, va="top", bbox=paper)
    left.set(xlim=(-2.5, 5.75), ylim=(-.05, 2.14), xlabel="Difference in strict pair direction (percentage points)")
    left.xaxis.set_major_locator(FixedLocator([-2, 0, 2, 4, 5]))
    left.set_yticks([1.38, .50], ["Ordinary", "Swapped"], fontsize=10)
    left.tick_params(axis="y", length=0, pad=12)
    left.tick_params(axis="x", length=4)
    left.spines["left"].set_visible(False)

    right.set_title("B   Exact raw-objective certificates", loc="left", pad=30)
    right.text(0, 1.035, "Capacity constructions used the target labels",
               transform=right.transAxes, fontsize=9.2, color=SECONDARY)
    x_ticks = (0, 1, 2)
    bar_width = .16
    shift = (-.27, -.09, .09, .27)
    legend = ["Best frozen E495", *CAPACITY_SCALE]
    for i, (values, label, color) in enumerate(zip(counts, legend, COLORS)):
        coords = [x + shift[i] for x in x_ticks]
        right.bar(coords, values, width=bar_width, color=color, label=label, zorder=3)
        for x, y in zip(coords, values):
            right.text(x, y + 10, str(y), color=INK, fontsize=8.8, ha="center", va="bottom")
    right.hlines(eligible, 1.60, 2.39, colors="#756a5d", linestyles=(0, (3, 3)), linewidth=1.2, zorder=2)
    right.text(2, eligible + 13, f"{eligible} support-size ceiling", color="#64594e", fontsize=8.7, ha="center")
    right.set(xlim=(-.48, 2.47), ylim=(0, 461), ylabel=f"Whole pairs (out of {n})")
    right.set_xticks(x_ticks, ["Pair direction", "Raw strict", "Raw strict + both\ncomplete@5"], fontsize=10)
    right.yaxis.set_major_locator(FixedLocator([0, 100, 200, 300, 400]))
    right.grid(axis="y", color=GRID, linewidth=.65, zorder=0)
    right.tick_params(axis="both", length=0, pad=7)
    handles, names = right.get_legend_handles_labels()
    right.legend(handles, names, ncol=2, frameon=False, fontsize=9.1,
                 loc="upper right", bbox_to_anchor=(.99, .91),
                 handletextpad=.52, columnspacing=1.0, labelspacing=.42)
    right.spines["left"].set_visible(False)

    fig.text(.108, .080, "Intervals resample the same 401 components across matched checkpoints.",
             fontsize=9.1, color=SECONDARY)
    fig.text(.108, .044,
             "Best frozen E495 is computed separately per metric. The support-size ceiling applies to complete@5 only.",
             fontsize=9.1, color=SECONDARY)
    fig.savefig(output, dpi=320, facecolor="white", metadata={"Title": "ConditionalQA frozen transfer and exact capacity",
                 "Description": "Paired frozen-reader contrasts and exact shared-matrix lower bounds on 401 source components."})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, default=HERE / "receipts")
    parser.add_argument("--output", type=Path, default=HERE / "conditionalqa_transfer_geometry.png")
    args = parser.parse_args()
    plot(read(args.receipts), args.output)


if __name__ == "__main__":
    main()
