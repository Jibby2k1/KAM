#!/usr/bin/env python3
"""Plot native-document transfer effects and separately measured prefill."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

POLICIES = ("dense", "protected", "tail256", "tail1024")
LABELS = ("Fused dense", "Protected shortlist", "Final 256 dense", "Final 1024 dense")
COLORS = ("#2c405d", "#a66b4d", "#388780", "#3463a0")


def plot(scores_path, profile_path, output):
    summary = json.loads(scores_path.read_text())
    report = json.loads(profile_path.read_text())
    assert summary["protocol"] == report["protocol"]
    results = summary["table"]["full"]
    assert results["n"] == 48 and results["articles"] == 24
    timing = report["profiles"]
    assert [r["width"] for r in timing] == [2048, 4096, 8192]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 150,
                         "text.color": "#233143", "axes.labelcolor": "#233143", "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, (quality, latency) = plt.subplots(1, 2, figsize=(11.6, 4.8), width_ratios=(1, 1.05))
        fig.subplots_adjust(left=.23, right=.97, bottom=.18, top=.75, wspace=.35)
        fig.text(.04, .93, "Native document reading with a second backbone", fontsize=19, weight="bold")
        fig.text(.04, .865, "SmolLM2-1.7B-Instruct · 48 questions from 24 intact QuALITY articles · Apple M5")
        quality.axvline(0, color="#8994a1", linewidth=1, linestyle="--")
        spans = []
        for position, (name, color) in enumerate(zip(POLICIES, COLORS, strict=True)):
            y = len(POLICIES) - position - 1
            if name == "dense":
                estimate, low, high = 0., 0., 0.
            else:
                cell = results["contrasts"][name]["dense"]["balanced"]
                estimate = cell["mean"] * 100
                low, high = [100 * x for x in cell["paired_article_bootstrap95"]]
            spans.extend((estimate, low, high))
            quality.errorbar(estimate, y, xerr=[[estimate-low], [high-estimate]],
                             fmt="o", color=color, capsize=3, markersize=6, zorder=3)
            delay = [p["policies"][name]["p50_ms"] / 1000 for p in timing]
            latency.plot(range(3), delay, "o-", linewidth=1.8, color=color, label=LABELS[position])
        quality.set_yticks(range(len(POLICIES)), LABELS[::-1])
        quality.set(xlim=(min(spans)-4, max(spans)+4), ylim=(-.6, 3.6),
                    xlabel="Balanced accuracy change vs. dense (points)")
        quality.set_title("Held-out reading accuracy", loc="left", pad=12)
        quality.xaxis.grid(color="#e6ebf0")
        quality.tick_params(axis="y", length=0)
        quality.spines["left"].set_visible(False)
        latency.set(xticks=[0, 1, 2], xticklabels=["2,048", "4,096", "8,192"],
                    xlabel="Input tokens", ylabel="Median prefill (seconds)")
        latency.yaxis.grid(color="#e6ebf0")
        latency.set_title("Matched batch-one timing", loc="left", pad=12)
        latency.legend(loc="upper left", frameon=False, fontsize=8.5)
        fig.text(.04, .047, "Accuracy intervals resample whole articles. Timing includes shortlist construction and the reader.",
                 color="#546275", fontsize=9.2)
        fig.savefig(output, dpi=160, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "profile", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plot(args.scores, args.profile, args.output)
