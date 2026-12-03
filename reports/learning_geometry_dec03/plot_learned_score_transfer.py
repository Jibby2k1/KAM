"""Plot the two prespecified paired comparisons using public owner aggregates."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "scripts" / "replay_inputs"
STUDIES = (
    ("TinyStories", "#126b69", DATA / "learned_text_score_direction/assessment.safe.json",
     "primary_all_family_paired_nll_gains"),
    ("WikiText", "#a04938", DATA / "frozen_wikitext_score_transfer/assessment.safe.json",
     "primary_all_article_paired_effects_nats"),
)
CONTRASTS = ("affine_minus_residual_nll", "stock_minus_residual_nll")
LABELS = ("Relative to affine", "Relative to stock")
POSITION = ((3.25, 2.55), (1.2, 0.5))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": "#192e38",
                         "axes.edgecolor": "#b8c4c7", "xtick.color": "#344c56", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8.65, 3.0))
    fig.subplots_adjust(left=.325, right=.96, top=.87, bottom=.19)
    ax.set_facecolor("#f8fafb")
    ax.set_xlim(-.017, .007)
    ax.set_ylim(.1, 3.71)
    ax.axvline(0, color="#354b54", lw=1)
    ax.axvline(.001, color="#617984", lw=1, ls=(0, (3, 2)))
    ax.text(.00122, 3.83, "Practical threshold", color="#536b75", fontsize=8, clip_on=False)
    ax.text(-.00018, 3.83, "Zero", color="#354b54", fontsize=8, ha="right", clip_on=False)
    ax.xaxis.set_major_locator(MultipleLocator(.005))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.grid(axis="x", color="#e3e9eb", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.set_yticks([])
    ax.set_xlabel("Residual improvement in NLL (nats per byte)", labelpad=8)
    for (name, color, path, key), ys in zip(STUDIES, POSITION, strict=True):
        card = json.loads(path.read_text())[key]
        ax.text(-.249, sum(ys)/2, name, transform=ax.get_yaxis_transform(), ha="right", va="center", color=color,
                fontsize=11, fontweight="bold", clip_on=False)
        for contrast, label, y in zip(CONTRASTS, LABELS, ys, strict=True):
            measurement = card[contrast]
            point = measurement["mean_gain_nats_per_byte"]
            low, high = measurement["adjusted_interval"]
            ax.hlines(y, low, high, color=color, linewidth=2.1, zorder=3)
            ax.vlines([low, high], y-.095, y+.095, color=color, linewidth=1.14, zorder=3)
            ax.plot(point, y, marker="o", markersize=5.9, color=color, markeredgecolor="white",
                    markeredgewidth=.55, zorder=4)
            ax.text(-.022, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    color="#344c56", fontsize=8)
    pdf = HERE / "learned-score-transfer.pdf"
    png = REPO / "docs" / "demo" / "media" / "learned-score-transfer.png"
    fig.savefig(pdf, metadata={"Title": "Held nonlinear score learning and transfer",
                              "Creator": "KAM experiment replay", "CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=450, metadata={"Software": "KAM experiment replay"})


if __name__ == "__main__":
    main()
