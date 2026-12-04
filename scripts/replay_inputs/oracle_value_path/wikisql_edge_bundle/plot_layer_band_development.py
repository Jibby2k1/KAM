"""Render the sealed WikiSQL development band result."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


SOURCE_SHA = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
BANDS = ("1-8", "9-16", "17-24", "25-32")
ARMS = {"native_stock": "Stock", "9-16.cut_band": "Cut the band", "9-16.rotated_band_cut": "Rotated cut",
        "9-16.retain_band": "Retain the band", "9-16.rotated_band_add_back": "Rotated add-back"}
INK, MUTED, GRID = "#202a36", "#536172", "#dce5ed"
BLUE, GREEN, SHAM = "#376c9d", "#1d735d", "#8797a6"


def plot(receipt, output):
    source = receipt.read_bytes()
    if sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError("development receipt differs from the published result")
    data = json.loads(source)
    if data["nominee"] != "9-16" or tuple(data["eligible_bands"]) != ("9-16",):
        raise ValueError("development receipt has an unexpected nomination")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.5), gridspec_kw={"width_ratios": (1.25, 1)})
    fig.subplots_adjust(left=.105, right=.965, bottom=.18, top=.71, wspace=.40)
    fig.text(.048, .94, "Blocks 9–16 pass both evidence-read tests", fontsize=19, weight="bold")
    fig.text(.048, .87, "WikiSQL development · 48 table families · three fixed fits", fontsize=11, color=MUTED)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.8)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)

    for index, (kind, color, marker, label) in enumerate((
        ("cut", BLUE, "o", "Cut loss beyond rotation"),
        ("retention", GREEN, "D", "Retention gain beyond rotation"),
    )):
        for row, band in enumerate(BANDS):
            effect = data["bands"][band][kind]["factual_changed"]
            mean = effect["mean"]
            low, high = effect["simultaneous_95_interval"]
            left.errorbar(mean, row + (-.13, .13)[index], xerr=[[mean-low], [high-mean]],
                          fmt=marker, color=color, elinewidth=1.8, capsize=3, markersize=5.5,
                          label=label if row == 0 else None)
    left.axvspan(-.6, .2, color=GRID, alpha=.32, zorder=0)
    left.axvline(0, color=SHAM, linewidth=1)
    left.axvline(.2, color=SHAM, linewidth=1, linestyle="--")
    left.set(xlim=(-.55, 2.18), ylim=(3.43, -.43), xlabel="Gold-oriented effect (logits)",
             yticks=range(len(BANDS)), yticklabels=[band.replace("-", "–") for band in BANDS])
    left.set_title("A   Both comparisons by band", loc="left", weight="bold", fontsize=12)
    left.xaxis.set_major_locator(MultipleLocator(.5))
    fig.legend(*left.get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower left",
               bbox_to_anchor=(.048, .791), borderaxespad=0, ncol=2)

    counts = [data["scores"][arm]["strict_both_worlds_both_orders"]["correct"] for arm in ARMS]
    y = list(range(len(counts)))
    right.barh(y, counts, height=.55, color=[INK, BLUE, SHAM, GREEN, SHAM])
    for at, count in zip(y, counts, strict=True):
        right.text(count + 4, at, f"{count}", va="center", fontsize=9, weight="bold")
    right.set(xlim=(0, 144), ylim=(4.55, -.55), yticks=y, yticklabels=list(ARMS.values()),
              xlabel="Correct fact swaps (out of 144)")
    right.set_title("B   What changes in blocks 9–16", loc="left", weight="bold", fontsize=12)
    right.xaxis.set_major_locator(MultipleLocator(36))

    fig.text(.048, .066, "Intervals are simultaneous across eight contrasts. The dashed line at +0.20 marks the point-estimate floor.",
             fontsize=8.4, color=MUTED)
    fig.savefig(output.with_suffix(".png"), dpi=240)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path, help="figure stem without an extension")
    args = parser.parse_args()
    plot(args.receipt, args.output)
