"""Validate the article aggregates and visualize all-byte cache risk."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PAPER = "#fcfbf7"
INK = "#182738"
COLORS = ("#6f7e9d", "#00736d", "#a86436")


def verify(data):
    assert data["source"]["held_articles"] == 128 and data["source"]["held_windows"] == 2048
    assert data["fit"]["calibration_targets"] == 393216
    assert data["fit"]["constant"] == data["fit"]["grid"][np.argmin(data["fit"]["nll_by_constant"])]
    for key, n in (("fresh", 262144), ("publisher", 393216)):
        role = data["roles"][key]
        assert role["all"]["targets"] == n
        assert role["cache_wrong"]["targets"] + role["cache_can_supply"]["targets"] == role["cache_active"]["targets"]
        assert role["alphabetic"]["targets"] + role["other"]["targets"] == n
        for row in role.values():
            assert sum(row["targets_per_article"]) == row["targets"]
            for model, sums in row["sum_per_article"].items():
                assert np.isclose(sum(sums) / row["targets"], row["nll"][model], atol=1e-12, rtol=0)
        contribution = sum(role[b]["targets"] * role[b]["gain_over_counts"]["mean"]
                           for b in ("cache_wrong", "cache_can_supply"))
        assert np.isclose(contribution / n, role["all"]["gain_over_counts"]["mean"], atol=1e-12, rtol=0)
    gate = data["roles"]["fresh"]["all"]
    assert data["gate"] == (gate["gain_over_counts"]["mean"] >= .005
                            and gate["gain_over_counts"]["article_95_interval"][0] > 0
                            and gate["gain_over_rotated"]["mean"] > 0)


def plot(data, output):
    verify(data)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                        "axes.labelcolor": INK, "axes.edgecolor": "#98a5ae", "axes.spines.top": False,
                        "axes.spines.right": False, "axes.titleweight": "bold", "axes.facecolor": PAPER,
                        "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "xtick.color": INK,
                        "ytick.color": INK, "grid.color": "#dce2df"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.94))
    fig.text(.06, .956, "A word cache helps when it learns when to stay quiet", va="top", fontsize=20.4, fontweight="bold")
    fig.text(.06, .872, "Ordinary WikiText byte prediction with the same five-byte count model throughout.",
             va="top", fontsize=10.5, color="#496370")
    fig.subplots_adjust(left=.078, right=.97, top=.745, bottom=.215, wspace=.29)
    for ax, title in ((a, "How much does memory lower all-byte loss?"), (b, "Where does the fresh-set gain come from?")):
        ax.set_title(title, loc="left", pad=9, fontsize=10.7)
        ax.axhline(0, color="#859599", lw=.75)
        ax.grid(axis="y", linewidth=.6)
    x = np.arange(2)
    for i, (model, name) in enumerate(zip(("constant_cache", "calibrated_cache", "rotated_cache"),
                                          ("One weight", "Context gate", "Rotated letters"),
                                          strict=True)):
        scores = []
        for role in ("fresh", "publisher"):
            row = data["roles"][role]["all"]
            scores.append(1000 * (row["nll"]["counts"] - row["nll"][model]))
        spot = x + (i - 1) * .22
        a.bar(spot, scores, width=.19, label=name, color=COLORS[i], zorder=3)
        if i == 1:
            intervals = np.array([data["roles"][role]["all"]["gain_over_counts"]["article_95_interval"]
                                  for role in ("fresh", "publisher")]) * 1000
            v = np.asarray(scores)
            a.errorbar(spot, v, yerr=(v - intervals[:, 0], intervals[:, 1] - v),
                       color=INK, fmt="none", capsize=3, lw=.75, zorder=4)
    a.set_xticks(x, ("Fresh articles", "Publisher test"))
    a.set_ylabel("Gain over counts (millinats/byte)")
    a.legend(loc="lower left", frameon=False, fontsize=8.3)
    r = data["roles"]["fresh"]
    all_n = r["all"]["targets"]
    n = [r[k]["targets"] for k in ("cache_can_supply", "cache_wrong")]
    weights = [1000 * r[k]["gain_over_counts"]["mean"] * r[k]["targets"] / all_n
               for k in ("cache_can_supply", "cache_wrong")]
    n.append(all_n - sum(n))
    y = np.arange(3)
    b.bar(y, [*weights, 0], width=.56, color=(COLORS[1], COLORS[2], COLORS[0]), zorder=3)
    b.scatter(y[-1], 0, c=COLORS[0], s=15, zorder=4)
    names = ("Target in cache", "Target absent", "Cache inactive")
    b.set_xticks(y, [f"{label}\n{v / all_n:.1%} of bytes" for label, v in zip(names, n, strict=True)])
    b.set_xlim(-.57, 2.57)
    b.set_ylabel("Contribution to gain (millinats/all bytes)")
    b.annotate("Net gain 5.73", xy=(1.32, 5.73), ha="left", va="center", fontsize=9, color=INK)
    fig.savefig(output, dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.receipt.read_text()), args.image)
