"""Plot the frozen native SiLU margin and BF16 alignment diagnostics."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


SOURCE_SHA256 = "5e594790474ba0ca6780f7230f503f83633eec1fa13d013615011d6d75836c0a"
AGES = ("64", "256")
SEEDS = (731201, 731211, 731221)
INK = "#202a36"
MUTED = "#505e6b"
GRID = "#e3e9ed"
TEAL = "#217357"
PURPLE = "#8556a0"
MODES = (("odd", "Remove even", TEAL), ("amplify", "Amplify even", PURPLE))
FITS = (("#4b719e", "o"), ("#388268", "s"), ("#9e6129", "^"))


def read(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source differs from the frozen native SiLU receipt")
    data = json.loads(raw)
    if (data["study"] != "kam-live-token-even-development-v1" or data["stock_words_exact"] is not True
            or tuple(data["seeds"]) != SEEDS or data["source_counts"]["questions"] != 192
            or set(data["age_results"]) != set(AGES) or len(data["jobs"]) != len(SEEDS)):
        raise ValueError("Native SiLU sample roster changed")
    return data


def inputs(data):
    margins, cosines, ratios = {}, [], []
    for age in AGES:
        for mode, _, _ in MODES:
            record = data["age_results"][age][mode]["oriented_margin"]["relative_to_stock"]
            mean, (low, high) = record["mean"], record["pointwise_95"]
            if not all(map(math.isfinite, (low, mean, high))) or not low <= mean <= high:
                raise ValueError("Malformed pointwise paired margin interval")
            margins[age, mode] = mean, low, high
        rows = [item["coordinates"]["query"] for item in data["dose_by_seed"][age]["amplify"]]
        if len(rows) != len(SEEDS):
            raise ValueError("Amplification requires all three fixed fits")
        cosines.append([row["cosine_to_even"] for row in rows])
        ratios.extend(row["issued_from_stock_rms"] / row["odd_from_stock_rms"] for row in rows)
    if (not all(-1 <= cosine <= 1 for group in cosines for cosine in group)
            or not all(math.isfinite(ratio) and ratio > 0 for ratio in ratios)):
        raise ValueError("Malformed represented BF16 dose")
    return margins, tuple(zip(*cosines, strict=True)), ratios


def style_axis(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=9.4, pad=6)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def plot(data, output):
    margins, fit_cosines, ratios = inputs(data)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (outcome, alignment) = plt.subplots(1, 2, figsize=(9.25, 4.65), facecolor="white",
                                                 gridspec_kw={"width_ratios": [1.35, 1]})
        fig.subplots_adjust(left=0.194, right=0.96, bottom=0.22, top=0.726, wspace=0.40)
        fig.text(0.062, 0.943, "Native SiLU edits shifted margins by thousandths of a logit",
                 color=INK, fontsize=16.5, fontweight="bold", va="top")
        fig.text(0.062, 0.863, "HotpotQA development replay · 192 paired questions · 3 fixed fits",
                 color=MUTED, fontsize=10.5, va="top")
        outcome.set_title("Change relative to the stock branch", loc="left", color=INK,
                          fontsize=10.9, fontweight="bold", pad=11)
        ylabels = []
        for index, (age, (mode, label, color)) in enumerate((a, m) for a in AGES for m in MODES):
            y = (3.1, 2.3, 1.0, .2)[index]
            value, low, high = (1000 * delta for delta in margins[age, mode])
            outcome.errorbar(value, y, xerr=[[value - low], [high - value]], color=color,
                             fmt="o" if mode == "odd" else "s", markersize=6.2, elinewidth=1.75,
                             capsize=3.4, linewidth=1.4, zorder=3)
            ylabels.append((y, f"{age} · {label}"))
        ys, labels = zip(*ylabels, strict=True)
        outcome.set_yticks(ys, labels)
        outcome.set(xlim=(-8.5, 9.0), ylim=(-.4, 3.7), xticks=(-8, -4, 0, 4, 8))
        outcome.axvline(0, linewidth=0.95, color=MUTED, zorder=1)
        outcome.set_xlabel("Gold-oriented margin change (×10⁻³ logits)", color=INK, fontsize=10, labelpad=8)
        style_axis(outcome, "x")

        alignment.set_title("Nominal amplification after BF16", loc="left", color=INK,
                            fontsize=10.9, fontweight="bold", pad=11)
        for (color, marker), cosines, seed in zip(FITS, fit_cosines, SEEDS, strict=True):
            alignment.plot((0, 1), cosines, marker=marker, markersize=5.8, linewidth=1.35,
                           color=color, label=str(seed), zorder=3)
        alignment.yaxis.set_major_locator(MultipleLocator(.25))
        alignment.set(xlim=(-.15, 1.15), ylim=(0, 1), xticks=(0, 1), xticklabels=AGES)
        alignment.set_ylabel("Cosine with the even direction", color=INK, fontsize=9.6, labelpad=7)
        alignment.set_xlabel("Training updates", color=INK, fontsize=10, labelpad=8)
        alignment.legend(loc="upper left", labelcolor=MUTED, frameon=False, fontsize=8, handlelength=1.4)
        style_axis(alignment, "y")

        fig.text(0.062, 0.098, "Intervals are pointwise paired 95% intervals across questions at each update.",
                 color=MUTED, fontsize=8.9)
        fig.text(0.062, 0.050,
                 f"Amplification and removal had nearly equal query-edit RMS norms (ratio {min(ratios):.3f}–{max(ratios):.3f}).",
                 color=MUTED, fontsize=8.9)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("even-development.safe.json"))
    parser.add_argument("--output", type=Path,
                        default=script.parents[3] / "docs/demo/media/live-token-even-intervention")
    args = parser.parse_args()
    plot(read(args.source), args.output)


if __name__ == "__main__":
    main()
