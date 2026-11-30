#!/usr/bin/env python3
"""Plot the paired scorecard perplexity changes across two complete corpora."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE = "#fbfaf7"
INK = "#1c2833"
MUTED = "#506576"
GRID = "#d8e3e8"
GOV = "#176d68"
WIKI = "#8c502e"


def draw(wiki, gov, output):
    a, b = (json.loads(path.read_bytes()) for path in (wiki, gov))
    assert a["score_count"] == 289075 and b["targets"] == 2047873
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.35), sharey=True, facecolor=PAGE)
    figure.subplots_adjust(left=.17, right=.96, top=.73, bottom=.21, wspace=.23)
    figure.text(.075, .92, "The perplexity ranking depends on the corpus", fontsize=19, weight="bold", color=INK)
    figure.text(.075, .845, "Matched Llama 3 adapters, three seeds, identical targets within each corpus",
                fontsize=10, color=MUTED)
    entries = (("GovReport · 8K", "8192", False), ("GovReport · 4K", "4096", False),
               ("WikiText · 8K", "8192", True), ("WikiText · 4K", "4096", True))
    pairings = (("Fixed-memory KAM vs. dot", "kam-vs-dot", "fixed-kam-vs-dot"),
                ("Live top-four vs. soft", "top4-linear-vs-soft-linear", "live-top4-vs-soft"))
    for ax, (name, wiki_key, gov_key) in zip(axes, pairings, strict=True):
        ax.set_title(name, loc="left", color=INK, fontsize=11.5, weight="bold", pad=14)
        ax.set_facecolor(PAGE)
        ax.set_xlim(-1.18, 1.82)
        ax.set_ylim(-.46, 3.56)
        ax.set_yticks(range(4), [k for k, _, _ in entries][::-1])
        ax.set_xticks([-1, -.5, 0, .5, 1, 1.5], ["−1%", "−0.5%", "0%", "+0.5%", "+1%", "+1.5%"])
        ax.tick_params(axis="both", length=0, pad=5, labelsize=8.5, colors=MUTED)
        ax.grid(axis="x", linewidth=.8, color=GRID)
        ax.axvline(0, linewidth=1.2, color=MUTED, alpha=.75)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, (_, width, is_wiki) in enumerate(entries):
            if is_wiki:
                cell = a["results"][width]["comparisons"][wiki_key]
                value, limits, color = cell["relative_ppl"], cell["document_bootstrap95"], WIKI
            else:
                cell = b["outcome"][width]["contrasts"][gov_key]
                value, limits, color = cell["mean"], cell["paired95"], GOV
            x, lo, hi = (100*f for f in (value, *limits))
            ax.errorbar(x, 3-i, xerr=[[x-lo], [hi-x]], fmt="o", markersize=5.4, color=color,
                        capsize=3, linewidth=1.6)
            label = f"{x:+.2f}%".replace("-", "−")
            ax.text(x + .10 if x < 1.12 else x - .17, 3-i+.17, label, fontsize=8.6, color=color,
                    ha="left" if x<1.12 else "right")
    figure.text(.17, .085, "Negative values favor the first model. Bars are paired 95% intervals. Boundaries and stride differ by corpus.",
                fontsize=8.4, color=MUTED)
    figure.savefig(output, dpi=160, facecolor=PAGE)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("wikitext", "govreport", "output"):
        parser.add_argument(arg, type=Path)
    config = parser.parse_args()
    draw(config.wikitext, config.govreport, config.output)
