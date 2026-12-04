"""Render the exact generated signed-moment corruption aggregate."""
from argparse import ArgumentParser
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

RECEIPT_SHA256 = "d7ca4740ea144f45c7a5d9061d126c4b513cd485acccbd074ae5528a65760c66"
PROTOCOL_SHA256 = "5f158cc2d24257c61d4d052c0533b71c7620fa7b702a66647ce0c47bfb01a5e3"
AGES = (128, 512, 2048)
FITS = tuple(str(seed) for seed in range(731581, 731593))
REGIMES = ("clean", "uniform", "largest_gap")
ARMS = ("signed_moment", "stock_gradient", "direct_ridge")
LENGTHS, FAMILIES_PER_LENGTH = (8, 12, 16), 1024
N = len(FITS) * len(LENGTHS) * FAMILIES_PER_LENGTH
INK, MUTED, GRID = "#192d37", "#486170", "#dce7ed"
CLEAN, UNIFORM, TARGET, COUNT = "#086d7e", "#3558a0", "#a44727", "#475b68"
METHOD_COLORS = ("#076d80", "#ad5727", "#5f519b")
REGIME_TITLES = ("Clean", "Uniform", "Largest gap")
AGE_LABELS = [f"{age:,}" for age in AGES]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, abs_tol=2e-14, rel_tol=1e-12)


def finite(value, minimum, maximum=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def spread(values):
    return mean(values), min(values), max(values)


def exact_input(path):
    coded = path.read_bytes()
    decoded = gzip.decompress(coded) if coded.startswith(b"\x1f\x8b") else coded
    need(hashlib.sha256(decoded).hexdigest() == RECEIPT_SHA256, "Aggregate bytes do not match the frozen SHA-256")
    return json.loads(decoded)


def extract(receipt):
    need(receipt["study"] == "kam-clause-signed-moment-corruption-v1" and receipt["phase"] == "held-safe"
         and receipt["authority"]["protocol_sha256"] == PROTOCOL_SHA256
         and receipt["ages"] == list(AGES) and tuple(map(str, receipt["seeds"])) == FITS
         and tuple(receipt["regimes"]) == REGIMES and tuple(receipt["learned_arms"]) == ARMS
         and tuple(receipt["held_lengths"]) == LENGTHS and receipt["held_families_per_length"] == FAMILIES_PER_LENGTH
         and receipt["private_case_records_exported"] is False and receipt["teacher_or_label_tape_exported"] is False,
         "Unexpected scope or fixed-fit denominator")
    fit_rows, held = (receipt[key] for key in ("fixed_fit_corruption", "held_scopes"))
    need(set(fit_rows) == set(held) == set(FITS), "A registered paired fit is missing")
    needed_ages, needed_lengths = set(map(str, AGES)), set(map(str, LENGTHS))
    data = {}
    all_zero = 0
    for age in AGES:
        key = str(age)
        result = {}
        for regime in REGIMES:
            fitting = [fit_rows[fit][key][regime] for fit in FITS]
            trials = [held[fit]["by_age"][key][regime] for fit in FITS]
            need(all(set(fit_rows[fit]) == set(held[fit]["by_age"]) == needed_ages
                     and set(fit_rows[fit][key]) == set(held[fit]["by_age"][key]) == set(REGIMES) for fit in FITS),
                 "Missing checkpoint or corruption regime")
            flips = 0 if regime == "clean" else age // 3
            need(all(row["families"] == age and row["flips"] == flips for row in fitting), "Invalid nominal label flip count")
            gap = [row["gap_weighted_flip_fraction"] for row in fitting]
            need(all(finite(q, 0., 1.) for q in gap), "Invalid gap-weighted flip fraction")
            for row, q in zip(fitting, gap, strict=True):
                expected = row["mean_unsigned_gap"] * (1. - 2. * q)
                need(close(expected, row["predicted_realized_projection"]), "Gap and projection arithmetic disagree")
                need(abs(row["observed_raw_projection"] - expected) <= 8e-6 + 4e-6 * abs(expected),
                     "Measured projection falls outside the frozen tolerance")
            directions = {}
            performance = {}
            for arm in (*ARMS, "stock_only"):
                if arm in ARMS:
                    unit = [row["directions"][arm] for row in fitting]
                    need(all(finite(row["teacher_cosine"], -1., 1.) and finite(row["dose"], 0.) for row in unit),
                         "Invalid signed direction or calibration coefficient")
                    directions[arm] = spread([row["teacher_cosine"] for row in unit])
                    if regime == "largest_gap":
                        need(all(row["dose"] == 0. for row in unit), "Largest-gap calibration did not replay exact zero dose")
                        all_zero += len(unit)
                cases = [fit[arm] for fit in trials]
                need(all(set(row) == needed_lengths for row in cases), "Held length missing in a fit")
                flat = [row[str(n)] for row in cases for n in LENGTHS]
                for item in flat:
                    need(item["families"] == FAMILIES_PER_LENGTH and type(item["strict_correct"]) is int
                         and 0 <= item["strict_correct"] <= FAMILIES_PER_LENGTH and finite(item["mean_nll"], 0.), "Invalid held metric")
                if regime == "largest_gap" and arm in ARMS:
                    need(all(row[arm] == row["stock_only"] for row in trials), "Largest-gap held cells differ from stock-only")
                correct = sum(row["strict_correct"] for row in flat)
                held_nll = mean(row["mean_nll"] for row in flat)
                aggregate = receipt["pooled_descriptive"][key][regime][arm]
                need(aggregate["families"] == N and close(aggregate["strict_accuracy"], correct / N)
                     and close(aggregate["mean_nll"], held_nll), "Held pooled metrics do not reproduce from integer strata")
                fit_accuracy = [sum(row[str(n)]["strict_correct"] for n in LENGTHS) / (len(LENGTHS) * FAMILIES_PER_LENGTH) for row in cases]
                performance[arm] = {"accuracy": spread(fit_accuracy), "correct": correct, "nll": held_nll}
            result[regime] = {"ordinary": flips / age, "gap": spread(gap), "cosine": directions, "performance": performance}
        data[age] = result
    need(all_zero == len(FITS) * len(AGES) * len(ARMS), "Coalesced zero-dose count changed")
    need(len({data[age][regime]["performance"]["stock_only"]["correct"] for age in AGES for regime in REGIMES}) == 1,
         "Stock-only held denominator changed")
    return data, all_zero


def style(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.grid(axis="y", color=GRID, linewidth=.8)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", which="both", length=0, labelsize=9, colors=MUTED, pad=5)
    axis.set(xlim=(-.16, 2.17), xticks=range(len(AGES)), xticklabels=AGE_LABELS)


def series(axis, rows, color, *, label=None, marker="o", linestyle="-", spread_alpha=.14, zorder=4):
    midpoint, low, high = zip(*rows, strict=True)
    if spread_alpha:
        axis.fill_between(range(len(AGES)), low, high, color=color, alpha=spread_alpha, linewidth=0, zorder=zorder - 2)
    line, = axis.plot(range(len(AGES)), midpoint, color=color, linewidth=1.85, marker=marker, markersize=5.8,
                      markerfacecolor="white" if marker == "o" else color, markeredgewidth=1.3,
                      linestyle=linestyle, label=label, zorder=zorder)
    return line


def fig_legend(fig, handles, *, x, y, columns):
    frame = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(x, y), ncol=columns,
                       frameon=False, fontsize=8.3, handlelength=2.0, handletextpad=.55,
                       columnspacing=.95, borderaxespad=0.)
    for item in frame.get_texts():
        item.set_color(MUTED)


def corruption_panel(fig, axis, points):
    threshold = .50
    axis.axhline(threshold, color=COUNT, linestyle=(0, (2, 2)), linewidth=1.2, zorder=2)
    uniform = series(axis, [points[age]["uniform"]["gap"] for age in AGES], UNIFORM, label="Uniform gap share", marker="o")
    targeted = series(axis, [points[age]["largest_gap"]["gap"] for age in AGES], TARGET, label="Largest-gap share", marker="D")
    nominal, = axis.plot(range(len(AGES)), [points[age]["uniform"]["ordinary"] for age in AGES], color=COUNT,
                         linewidth=1.25, linestyle=(0, (1, 2)), label="Count share · both", zorder=3)
    style(axis)
    axis.set(ylim=(.26, .625), yticks=[.30, .40, .50, .60])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.0f}%"))
    axis.set_ylabel("Share flipped", fontsize=9.3, color=INK)
    axis.set_xlabel("Training labels", fontsize=9.2, color=INK, labelpad=6)
    axis.text(.045, .718, "50% cancels the teacher projection", transform=axis.transAxes, color=MUTED, fontsize=8.25)
    fig_legend(fig, [uniform, targeted, nominal], x=.105, y=.783, columns=3)


def align_panels(fig, panels, points):
    markers, patterns = ("o", "s", "^"), ("-", (0, (3, 2)), "-")
    for slot, (axis, regime, title) in enumerate(zip(panels, REGIMES, REGIME_TITLES, strict=True)):
        axis.axhline(0., linewidth=.9, color=COUNT, linestyle=(0, (2, 2)), zorder=2)
        for j, arm in enumerate(ARMS):
            series(axis, [points[age][regime]["cosine"][arm] for age in AGES], METHOD_COLORS[j],
                   marker=markers[j], linestyle=patterns[j], spread_alpha=.13 if j == 0 else 0, zorder=4 + j)
        style(axis)
        axis.set(ylim=(-1.08, 1.075), yticks=[-1., 0., 1.], title=title)
        axis.title.set(color=INK, fontsize=9.5, fontweight="bold")
        if slot:
            axis.set_yticklabels([])
        else:
            axis.set_ylabel("Signed teacher cosine", fontsize=9.2, color=INK)
        if slot == 1:
            axis.set_xlabel("Training labels", fontsize=9.2, color=INK, labelpad=6)
    names = ("Signed moment", "Stock gradient", "Direct ridge")
    handles = [Line2D([], [], color=color, marker=marker, linestyle=dash, linewidth=1.65, markersize=5., label=name,
                      markerfacecolor="white" if marker == "o" else color)
               for color, marker, name, dash in zip(METHOD_COLORS, markers, names, patterns, strict=True)]
    fig_legend(fig, handles, x=.536, y=.795, columns=3)


def accuracy_panel(fig, axis, notes, points, zero_doses):
    ridge = lambda regime: [points[age][regime]["performance"]["direct_ridge"]["accuracy"] for age in AGES]
    clean = series(axis, ridge("clean"), CLEAN, label="Clean · ridge")
    uniform = series(axis, ridge("uniform"), UNIFORM, label="Uniform · ridge", marker="s")
    collapse = series(axis, ridge("largest_gap"), TARGET, label="Largest gap · all three / stock", marker="D", linestyle=(0, (3, 2)))
    style(axis)
    axis.set(ylim=(.442, 1.035), yticks=[.5, .65, .8, 1.])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.0f}%"))
    axis.set_ylabel("Strict family accuracy", fontsize=9.2, color=INK)
    axis.set_xlabel("Training labels", fontsize=9.2, color=INK, labelpad=6)
    fig_legend(fig, [clean, uniform, collapse], x=.105, y=.391, columns=3)
    notes.set_axis_off()
    terminal = points[AGES[-1]]["largest_gap"]["performance"]["stock_only"]
    number, rate = terminal["correct"], 100 * terminal["accuracy"][0]
    notes.text(0., .935, "Largest-gap labels", color=INK, fontsize=11.1, fontweight="bold", va="top")
    notes.text(0., .684, f"{rate:.2f}%", color=TARGET, fontsize=21.0, fontweight="bold", va="center")
    notes.text(.44, .68, f"{number:,}/{N:,}\nstrict families per arm and age", color=MUTED, fontsize=8.8, va="center")
    notes.text(0., .46, f"Clean calibration chose zero scale\nfor all {zero_doses} learned arm × age × seed cells.",
               color=INK, fontsize=9.0, va="top", linespacing=1.28)
    notes.text(0., .145, f"Stock-only held NLL  {terminal['nll']:.4f}", color=MUTED, fontsize=8.7, va="center")


def draw(points, zero_doses, prefix):
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}):
        fig = plt.figure(figsize=(11.7, 7.3), facecolor="white")
        fig.text(.066, .955, "Largest-gap label flips reverse learned alignment", fontsize=18.2, va="top", fontweight="bold", color=INK)
        fig.text(.066, .9, "Generated clause binding · 12 paired seeds · clean held families at lengths 8, 12 and 16",
                 fontsize=9.8, va="top", color=MUTED)
        for x, y, heading in ((.104, .846, "A   How much teacher gap is flipped"),
                              (.534, .846, "B   Direction relative to the known teacher"),
                              (.104, .446, "C   Held accuracy after scalar calibration")):
            fig.text(x, y, heading, fontsize=11.7, fontweight="bold", color=INK)
        first = fig.add_axes((.116, .528, .342, .218))
        angles = [fig.add_axes((x, .528, .120, .218)) for x in (.552, .697, .842)]
        last = fig.add_axes((.116, .137, .531, .217))
        note = fig.add_axes((.710, .13, .26, .222))
        corruption_panel(fig, first, points)
        align_panels(fig, angles, points)
        accuracy_panel(fig, last, note, points, zero_doses)
        fig.text(.066, .046, "Shading shows the observed min–max across the 12 paired seeds. In panel B it applies to the signed moment.",
                 color=MUTED, fontsize=8.45)
        title = "Teacher-gap corruption and learned covariance direction"
        source = f"Decompressed aggregate SHA-256 {RECEIPT_SHA256}"
        try:
            fig.savefig(prefix.with_suffix(".png"), dpi=300, metadata={"Software": "KAM scientific figures", "Description": source})
            fig.savefig(prefix.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "Title": title,
                                                               "Subject": source, "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True, help="exact JSON or gzip-compressed JSON aggregate")
    parser.add_argument("--output", type=Path, required=True, help="fresh figure output prefix")
    args = parser.parse_args()
    need(not args.output.with_suffix(".png").exists() and not args.output.with_suffix(".pdf").exists(), "Output prefix must be fresh")
    points, zeros = extract(exact_input(args.receipt))
    draw(points, zeros, args.output)


if __name__ == "__main__":
    main()
