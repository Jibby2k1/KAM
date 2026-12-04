"""Reproduce the held WikiSQL half-band figure from its exact public-safe receipt."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
RECEIPT_SHA256 = "7b76fd818966462de1b890b96b434a51f2b10a8aae86771305eea65a2e2312c3"
SEEDS = (731201, 731211, 731221)
FAMILIES, MIRRORS = 48, 2
DENOMINATOR = FAMILIES * len(SEEDS)
BANDS = (
    ("half_band", "9-12", "Blocks 9–12", "#00766d", "o"),
    ("parent_band", "9-16", "Blocks 9–16", "#4b5c8a", "D"),
)
CONTRASTS = (
    ("rotated_cut_minus_cut", "Rotated cut − cut"),
    ("retain_minus_rotated_add_back", "Retain − rotated add-back"),
)
INK, MUTED, GRID = "#1b2933", "#516371", "#dfe7eb"
BASELINES = (
    ("native_stock", "Native stock", "#4d6575"),
    ("all_layer_cut", "All-layer cut", "#a4b1bb"),
)


def strict_count(receipt, arm):
    row = receipt["scores"][arm]["strict_both_worlds_both_orders"]
    fits = row["correct_by_seed"]
    if (row["denominator"] != DENOMINATOR or row["denominator_per_seed"] != FAMILIES
            or len(fits) != len(SEEDS) or any(type(n) is not int or not 0 <= n <= FAMILIES for n in fits)
            or sum(fits) != row["correct"]):
        raise ValueError("The strict recovery denominator or fixed-fit counts disagree")
    return row["correct"]


def interval(row):
    mean, by_fit = row["mean"], row["mean_by_seed"]
    low, high = row["simultaneous_95_interval"]
    if (not all(map(isfinite, (low, mean, high, *by_fit))) or not 0 < low <= mean <= high
            or len(by_fit) != len(SEEDS) or not isclose(sum(by_fit) / len(SEEDS), mean, abs_tol=1e-13)):
        raise ValueError("A registered simultaneous interval or fixed-fit mean disagrees")
    return low, mean, high


def load(path):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != RECEIPT_SHA256:
        raise ValueError("The held half-band receipt does not match its frozen bytes")
    receipt = json.loads(payload)
    if (receipt["study"] != "kam-wikisql-held-half-confirmation-owner-grade-v1"
            or receipt["decision"] != "held_half_band_pass"
            or receipt["paired_families"] != FAMILIES or receipt["mirrors_per_world"] != MIRRORS
            or tuple(receipt["fixed_seeds"]) != SEEDS
            or receipt["worlds"] != ["factual", "changed", "sham"]
            or receipt["nominee"] != BANDS[0][1] or receipt["parent_band_interval"] != BANDS[1][1]
            or receipt["bootstrap"]["band_intervals"] !=
            "95th percentile maximum absolute centered deviation within each two-contrast band"
            or receipt["all_twelve_blinded_pages_authenticated_before_owner_orientation"] is not True
            or receipt["other_bands_closed"] is not True):
        raise ValueError("The held receipt lacks the registered family, mirror, and band commitments")

    contrasts, counts = {}, [(name, strict_count(receipt, key), color) for key, name, color in BASELINES]
    for section, band, _, color, _ in BANDS:
        evaluated = receipt[section]
        if evaluated["interval"] != band or evaluated["passed"] is not True:
            raise ValueError("The expected held band did not pass")
        contrasts[band] = []
        for key, _ in CONTRASTS:
            row = evaluated["primary"][key]
            if row["gate"]["passed"] is not True:
                raise ValueError("An intended band contrast missed its preregistered gate")
            contrasts[band].append(interval(row["factual_changed"]))
        retained = strict_count(receipt, band + ".retain_band")
        paired = evaluated["retain_minus_stock"]["strict_both_worlds_both_orders_change"]["mean"]
        if not isclose(paired, (retained - counts[0][1]) / DENOMINATOR, abs_tol=1e-13):
            raise ValueError("Discrete retention and paired contrast disagree")
        counts.append((f"Retain {band.replace('-', '–')}", retained, color))
    return contrasts, counts


def style_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.75)
    axis.tick_params(axis="both", length=0, labelsize=9.2, pad=6, colors=MUTED)
    axis.spines[:].set_visible(False)


def plot(contrasts, counts, output):
    style = {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, (effects, discrete) = plt.subplots(2, 1, figsize=(8.2, 6.0), facecolor="white",
                                               gridspec_kw={"height_ratios": [1.04, .96]})
        fig.subplots_adjust(left=.262, right=.948, bottom=.206, top=.77, hspace=.58)
        fig.text(.06, .953, "A four-layer evidence-read effect replicates",
                 fontsize=17.2, fontweight="bold", va="top", color=INK)
        fig.text(.06, .903, "Independent WikiSQL holdout · 48 families × 3 fixed fits · two answer orders",
                 fontsize=10, color=MUTED, va="top")
        fig.legend(handles=[Line2D([], [], marker=marker, color=color, linestyle="None",
                                   markersize=5.5, label=label)
                            for _, _, label, color, marker in BANDS],
                   loc="upper left", bbox_to_anchor=(.055, .865), borderaxespad=0,
                   fontsize=9.2, ncol=2, frameon=False, labelcolor=INK)

        style_axis(effects)
        effects.set_title("A   Effects against matched rotations", loc="left", color=INK,
                          fontsize=11.6, fontweight="bold", pad=9)
        effects.set(xlim=(0, 2.75), ylim=(1.5, -.52))
        effects.set_xticks((0, .5, 1., 1.5, 2.))
        effects.set_yticks(range(len(CONTRASTS)), [label for _, label in CONTRASTS])
        for index, (_, band, _, color, marker) in enumerate(BANDS):
            offset = (-.155, .155)[index]
            for row, (low, center, high) in enumerate(contrasts[band]):
                y = row + offset
                effects.errorbar(center, y, xerr=[[center - low], [high - center]], fmt=marker,
                                 color=color, elinewidth=1.45, markersize=5.4, capsize=3)
                effects.text(2.13, y, f"{center:+.2f} [{low:.2f}, {high:.2f}]",
                             color=color, va="center", fontsize=8.5)
        effects.set_xlabel("Gold-oriented answer margin difference (logits)", labelpad=7, color=INK)

        style_axis(discrete)
        discrete.set_title("B   Strict joint recovery", loc="left", color=INK, fontsize=11.6,
                           fontweight="bold", pad=10)
        discrete.set(xlim=(0, DENOMINATOR), ylim=(len(counts) - .45, -.55))
        discrete.set_xticks(range(0, DENOMINATOR + 1, FAMILIES))
        discrete.set_yticks(range(len(counts)), [name for name, _, _ in counts])
        for y, (_, number, color) in enumerate(counts):
            discrete.barh(y, number, height=.51, color=color, edgecolor="none")
            discrete.text(number + 2.4, y, str(number), color=INK, va="center", fontsize=9.2,
                          fontweight="bold")
        discrete.set_xlabel(f"Correct family–fit pairs (of {DENOMINATOR})", labelpad=6, color=INK)

        fig.text(.06, .097, "Whiskers are paired 95% intervals, simultaneous for the two contrasts within each band.",
                 fontsize=8.65, color=MUTED)
        fig.text(.06, .067, "Cut suppresses the evidence reads inside the band. Retain suppresses those outside it.",
                 fontsize=8.65, color=MUTED)
        fig.text(.06, .037, "Strict recovery requires both factual and changed worlds correct in both answer orders.",
                 fontsize=8.65, color=MUTED)
        metadata = f"Held half-band safe receipt SHA-256 {RECEIPT_SHA256}"
        try:
            fig.savefig(output.with_suffix(".png"), dpi=300, facecolor="white", metadata={"Description": metadata})
            fig.savefig(output.with_suffix(".pdf"), facecolor="white",
                        metadata={"Title": "Held WikiSQL half-band confirmation", "Subject": metadata,
                                  "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE.parents[3] / "docs/demo/media/wikisql-held-half-confirmation")
    args = parser.parse_args()
    plot(*load(args.held), args.output)


if __name__ == "__main__":
    main()
