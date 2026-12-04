"""Plot the eight-layer WikiSQL sender intervention from its safe aggregate receipt."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
RECEIPT_SHA256 = "e478e93b3f294fe6f52b8f684a10a7cd894b0e101cafa8f201e6a8a3cfc4bc51"
PROTOCOL_SHA256 = "08af147971d23ec67ed126e1a3e7acd3093af6c5ccb976d9ae5709292738030d"
STUDY = "kam-wikisql-development-band-source-specificity-owner-grade-v1"
FITS = (731201, 731211, 731221)
STOCK, ANCHOR = "native_stock", "band_anchor_cut"
EVIDENCE, UNION = "band_nonanchor_cut", "band_combined_cut"
DISTANCE, MASS = "band_distance_background_cut", "band_mass_background_cut"
STRICT = "strict_both_worlds_both_orders"
PRIMARY = "distance_background_minus_nonanchor"
INK, MUTED, GRID = "#202e3b", "#4d5b68", "#e0e8ed"
STOCK_COLOR, FIRST_COLOR, EVIDENCE_COLOR = "#657789", "#8daab9", "#82509a"
COMBINED_COLOR, BACKGROUND_COLOR = "#475a72", "#08736c"
BAR_STYLE = {
    STOCK: ("Unchanged Flash", STOCK_COLOR),
    ANCHOR: ("First-block cut", FIRST_COLOR),
    EVIDENCE: ("Non-anchor evidence cut", EVIDENCE_COLOR),
    UNION: ("Combined cut", COMBINED_COLOR),
    DISTANCE: ("Nearest background cut", BACKGROUND_COLOR),
    MASS: ("Mass-matched background cut", BACKGROUND_COLOR),
}
EFFECT_STYLE = (
    (PRIMARY, "Nearest background − non-anchor", BACKGROUND_COLOR),
    ("stock_minus_nonanchor", "Stock − non-anchor evidence", EVIDENCE_COLOR),
    ("stock_minus_combined", "Stock − combined cut", COMBINED_COLOR),
    ("stock_minus_anchor", "Stock − first-block cut", STOCK_COLOR),
    ("stock_minus_distance_background", "Stock − nearest background", STOCK_COLOR),
    ("anchor_nonanchor_margin_interaction", "First block × non-anchor", STOCK_COLOR),
)


def strict_count(stats, families):
    correct, denominator = stats["correct"], stats["denominator"]
    by_fit = stats["correct_by_seed"]
    if (type(correct) is not int or type(denominator) is not int or denominator != families * len(FITS)
            or stats["denominator_per_seed"] != families or not 0 <= correct <= denominator
            or len(by_fit) != len(FITS) or any(type(n) is not int or not 0 <= n <= families for n in by_fit)
            or sum(by_fit) != correct):
        raise ValueError("strict correctness counts or fixed-fit denominators disagree")
    return correct, denominator


def scale(count):
    return 100 * count[0] / count[1]


def plot_input(receipt):
    if (receipt["study"] != STUDY or receipt["protocol_sha256"] != PROTOCOL_SHA256
            or tuple(receipt["fixed_seeds"]) != FITS or receipt["nominee"] != [9, 16]
            or receipt["primary_contrast"] != PRIMARY or receipt["held_input_opened"] is not False
            or not all(value is True for value in receipt["fidelity"].values())
            or receipt["bootstrap"]["interval"] != "pointwise percentile 95%"):
        raise ValueError("the receipt is outside the registered WikiSQL development comparison")

    sizes, reported = receipt["frozen_cohort_sizes"], receipt["scores"]
    all_n, near_n, mass_n = (sizes[key] for key in ("all", "distance_matched", "mass_matched"))
    if (all_n != receipt["source_families"] or not 0 <= mass_n <= near_n <= all_n
            or (mass_n > 0) != reported[MASS]["available"]
            or sizes["nonanchor_present"] != all_n):
        raise ValueError("the reported cohort sizes differ from the figure's within-cohort comparisons")
    all_rows = []
    for arm in (STOCK, ANCHOR, EVIDENCE, UNION):
        record = reported[arm]
        if record["compared_families"] != all_n or not record["available"]:
            raise ValueError("all-family plot cannot show an arm with a different cohort")
        all_rows.append((arm, strict_count(record[STRICT], all_n)))

    contrasts = receipt["contrasts"]
    near_rows = []
    if near_n:
        paired = contrasts[PRIMARY]["matched_arm_counts"]
        compared_stock = contrasts["stock_minus_distance_background"]["matched_arm_counts"]
        if paired[DISTANCE] != compared_stock[DISTANCE] or paired[DISTANCE] != reported[DISTANCE][STRICT]:
            raise ValueError("shared distance-matched background counts differ across receipts")
        for arm, value in ((STOCK, compared_stock[STOCK]), (DISTANCE, paired[DISTANCE]), (EVIDENCE, paired[EVIDENCE])):
            near_rows.append((arm, strict_count(value, near_n)))
    mass_rows = []
    if mass_n:
        p = contrasts["mass_background_minus_nonanchor"]["matched_arm_counts"]
        mass_rows = [(arm, strict_count(p[arm], mass_n)) for arm in (MASS, EVIDENCE)]

    effects = []
    specs = EFFECT_STYLE + ((("mass_background_minus_nonanchor", "Mass background − non-anchor", BACKGROUND_COLOR),) if mass_n else ())
    for name, caption, color in specs:
        entry = contrasts[name]
        if not entry["available"]:
            continue
        row = entry["factual_changed"]
        mean = row["mean"]
        lo, hi = row["paired_95_interval"]
        if not all(map(isfinite, (mean, lo, hi))) or not lo <= mean <= hi:
            raise ValueError("invalid pointwise paired-family interval")
        effects.append((caption, color, mean, lo, hi, name == PRIMARY))
    return all_n, near_n, mass_n, all_rows, near_rows, mass_rows, effects


def load(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != RECEIPT_SHA256:
        raise ValueError("expected the exact confirmed aggregate source-specificity receipt")
    return plot_input(json.loads(raw))


def base_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.75)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="both", length=0, colors=MUTED, pad=6, labelsize=9.3)


def bar_panel(ax, rows, title):
    base_axis(ax)
    ax.set_title(title, color=INK, fontweight="bold", loc="left", pad=8, fontsize=10.9)
    ax.set(xlim=(0, 112), xticks=(0, 25, 50, 75, 100))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    if not rows:
        ax.set_yticks([])
        ax.text(.03, .58, "No eligible comparison", transform=ax.transAxes, color=MUTED, fontsize=9.2)
        return
    ax.set_ylim(len(rows) - .55, -.54)
    ax.set_yticks(range(len(rows)), [BAR_STYLE[arm][0] for arm, _ in rows])
    for i, (arm, count) in enumerate(rows):
        value = scale(count)
        color = BAR_STYLE[arm][1]
        ax.barh(i, value, height=.54, color=color, linewidth=0)
        ax.text(value + 2.1, i, f"{count[0]}/{count[1]}", ha="left", va="center",
                color=INK, fontsize=9.2, fontweight="bold" if arm == EVIDENCE else "normal")


def number(value, *, signed=False):
    return format(value, "+.3f" if signed else ".3f").replace("-", "−")


def effects_panel(ax, effects):
    base_axis(ax)
    ax.set_title("C   Paired answer-margin differences", color=INK, fontweight="bold", loc="left", pad=10, fontsize=10.9)
    low = min((item[3] for item in effects), default=0.)
    high = max((item[4] for item in effects), default=0.)
    span = max(high, 0) - min(low, 0)
    spacing = max(span, 1) * .06
    ax.set_xlim(min(low, 0) - spacing, max(high, 0) + spacing)
    ax.set_ylim(len(effects) - .40, -.48)
    ax.axvline(0, color=MUTED, linewidth=.95, zorder=1)
    ax.set_yticks(range(len(effects)), [item[0] for item in effects])
    ax.set_xlabel("Difference in gold-answer margin (logits)", color=INK, labelpad=8)
    for tick, item in zip(ax.get_yticklabels(), effects, strict=True):
        if item[-1]:
            tick.set_color(BACKGROUND_COLOR)
            tick.set_weight("bold")
    for i, (_, color, mean, lo, hi, primary) in enumerate(effects):
        ax.errorbar(mean, i - .10, xerr=[[mean - lo], [hi - mean]], fmt="D" if primary else "o",
                    color=color, markersize=6. if primary else 5., elinewidth=1.7, capsize=3.1,
                    markerfacecolor=color, markeredgecolor=color, zorder=3)
        ax.text(.985, i + .22, f"{number(mean, signed=True)}  [{number(lo)}, {number(hi)}]",
                transform=ax.get_yaxis_transform(), ha="right", va="center", color=color, fontsize=8.6,
                fontweight="bold" if primary else "normal")


def render(data, output):
    n, near_n, mass_n, full, near, mass, effects = data
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(12.0, 6.5), facecolor="white")
        outer = fig.add_gridspec(1, 2, left=.184, right=.960, bottom=.235, top=.775,
                                 width_ratios=(1., 1.14), wspace=.67)
        left = outer[0].subgridspec(3 if mass else 2, 1,
                                   height_ratios=(4.0, 3., 2.) if mass else (4.0, 3.), hspace=.52)
        a = fig.add_subplot(left[0])
        b = fig.add_subplot(left[1])
        c = fig.add_subplot(outer[1])
        fig.text(.067, .946, "Which source reads support WikiSQL answers?",
                 fontsize=18.0, fontweight="bold", va="top", color=INK)
        fig.text(.067, .887, "Direct attention cuts in decoder blocks 9–16 · development families · three fixed fits",
                 fontsize=10.2, va="top", color=MUTED)
        bar_panel(a, full, f"A   All {n} families")
        bar_panel(b, near, f"B   {near_n} distance-matched families")
        a.tick_params(axis="x", labelbottom=False)
        if mass:
            last = fig.add_subplot(left[2])
            bar_panel(last, mass, f"Mass-matched subset · {mass_n} families")
            b.tick_params(axis="x", labelbottom=False)
        else:
            last = b
        last.set_xlabel("Strict correctness (% of family–fit pairs)", color=INK, labelpad=7)
        effects_panel(c, effects)
        fig.text(.067, .134, "Strict correctness requires both the factual and answer-changing worlds in both option orders.",
                 fontsize=9.0, va="bottom", color=MUTED)
        fig.text(.067, .101, "Whiskers show paired 95% bootstrap intervals over whole families. Positive background − non-anchor means the evidence cut hurt more.",
                 fontsize=9.0, va="bottom", color=MUTED)
        fig.text(.067, .065, f"Hard stock-mass matches at the registered 20% tolerance  {mass_n}/{near_n} distance-feasible families",
                 fontsize=9.1, va="bottom", color=INK, fontweight="bold")
        metadata = f"Verified aggregate SHA-256 {RECEIPT_SHA256}"
        fig.savefig(output.with_suffix(".png"), dpi=220, facecolor="white", metadata={"Description": metadata})
        fig.savefig(output.with_suffix(".pdf"), facecolor="white",
                    metadata={"Title": "WikiSQL anchor and non-anchor source specificity", "Subject": metadata,
                              "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "source-specificity.safe.json")
    parser.add_argument("--output", type=Path,
                        default=HERE.parents[3] / "docs/demo/media/wikisql-anchor-source-specificity")
    args = parser.parse_args()
    render(load(args.source), args.output)


if __name__ == "__main__":
    main()
