"""Visualize likelihood and order-response measurements from the audited replay."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(summary, output):
    fig, (likelihood, changes) = plt.subplots(
        1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]}, layout="constrained"
    )
    layouts = ("pooled", "pooled-pos", "ordered", "token", "token-bag")
    labels = ("Block means", "Tagged block means", "Tagged sub-blocks",
              "Tagged tokens", "Token bag")
    colors = ("#6a6a7f", "#705c88", "#117986", "#17649c", "#746540")
    for i, (layout, color) in enumerate(zip(layouts, colors)):
        for dose, offset, mark in (("0.25", -.12, "o"), ("1.0", .12, "s")):
            row = summary["comparisons"][f"short/0.0 minus {layout}/{dose}"]
            gain = row["gain"]
            low, high = row["interval"]
            name = f"Update ×{dose}" if i == 0 else None
            likelihood.errorbar(
                1000*gain, i+offset, xerr=[[1000*(gain-low)], [1000*(high-gain)]],
                marker=mark, markersize=5, linewidth=1.4, color=color, label=name, capsize=3,
            )
    likelihood.axvline(0, color="#aaaabb", linewidth=1)
    likelihood.set_yticks(range(len(labels)), labels)
    likelihood.invert_yaxis()
    likelihood.set_title("Ordinary next-token prediction", loc="left", weight="bold")
    likelihood.set_xlabel("Gain over short context (×0.001 nats/token)")
    likelihood.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)

    measured = summary["intervention"]
    teacher = measured["teacher_weighted_l2"]
    magnitude = [measured[f"{k}/length"]/teacher for k in layouts]
    changes.barh(range(len(labels)), magnitude, color=colors, height=.55)
    changes.set_yticks(range(len(labels)), labels)
    changes.invert_yaxis()
    changes.set_xlim(0, .087)
    changes.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    for i, value in enumerate(magnitude):
        label = f"{value:.1%}" if value > .0005 else "≈0%"
        changes.text(value+.002, i, label, va="center", color="#27273b")
    changes.set_title("After reversing each history block", loc="left", weight="bold")
    changes.set_xlabel("Mean change / teacher change (weighted length)")
    for panel in (likelihood, changes):
        panel.grid(axis="x", alpha=.18)
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(json.loads(a.summary.read_text()), a.output)
