"""Plot archived answer margins and the exact two-factor accounting."""

from argparse import ArgumentParser
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def figure(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.35), gridspec_kw={"width_ratios": [1.0, 1.0, 1.27]})
    fig.subplots_adjust(left=.07, right=.99, bottom=.22, top=.74, wspace=.41)
    panel = data["panels"]["all"]
    ages = data["steps"]
    palette = {"soft": "#0E6677", "top4": "#9B4E27"}
    labels = ["Soft linear", "Soft SiLU", "Top-four linear", "Top-four SiLU"]
    for ax, key, label in zip(axes[:2], ("center", "order_gap"), ("Average correct-answer margin", "Answer-order half-gap"), strict=True):
        ax.set_title(label, loc="left", fontsize=12)
        ax.axhline(panel["untouched"][key], color="#69758A", linestyle=(0, (2, 3)), lw=1.3)
        ax.set_xticks(ages)
        ax.set_xlabel("Training updates")
        ax.set_ylabel("Logits")
        ax.grid(axis="y", alpha=.19)
        for arm, values in panel["checkpoint_means"].items():
            policy, activation = arm.split("-")
            line_style, mark = ("-", "o") if activation == "linear" else ("--", "^")
            ax.plot(ages, [values[str(age)][key] for age in ages], label=arm,
                    color=palette[policy], ls=line_style, marker=mark, ms=5)
        ax.text(259, panel["untouched"][key], "untouched", horizontalalignment="right",
                verticalalignment="bottom", color="#566177", fontsize=9)
    axes[0].set_ylim(1.65, 2.36)
    axes[1].set_ylim(1.07, 2.96)
    ax = axes[2]
    ax.set_title("Strict accuracy change at update 256", loc="left", fontsize=12)
    ax.axvline(0, color="#7C8795", lw=1)
    ax.grid(axis="x", alpha=.19)
    positions = np.arange(4)
    contrasts = panel["versus_untouched"]
    for order, key, color in ((-.16, "center_bookkeeping", "#B05F3C"), (.16, "order_bookkeeping", "#24859C")):
        points = [100*row[key]["estimate"] for row in contrasts.values()]
        limits = np.asarray([row[key]["ci95"] for row in contrasts.values()])*100
        ax.errorbar(points, positions+order, xerr=(points-limits[:, 0], limits[:, 1]-points),
                    fmt="o", color=color, capsize=2.5, lw=1.25, ms=5)
    ax.set_yticks(positions, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(-10, 40)
    ax.set_xlabel("Contribution, percentage points")
    legends = [Line2D([], [], color=palette["soft"], label="Soft selection"),
               Line2D([], [], color=palette["top4"], label="Top-four selection"),
               Line2D([], [], color="#3B4654", marker="o", label="Linear"),
               Line2D([], [], color="#3B4654", marker="^", ls="--", label="SiLU")]
    fig.legend(handles=legends, loc="lower left", bbox_to_anchor=(.063, .027), ncol=4,
               frameon=False, fontsize=9, handlelength=2)
    fig.legend(handles=[Line2D([], [], color="#B05F3C", marker="o", label="Margin change"),
                       Line2D([], [], color="#24859C", marker="o", label="Order-gap change")],
              loc="lower right", bbox_to_anchor=(.99, .027), ncol=2, frameon=False, fontsize=9)
    fig.text(.07, .954, "Live-token adaptation mainly reduced answer-order sensitivity",
             fontsize=20, fontweight="bold", va="top", color="#142539")
    fig.text(.07, .851, "192 held HotpotQA questions, three fixed paired seeds. Whiskers resample whole questions.",
             fontsize=11, va="top", color="#465971")
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    data = json.loads(args.aggregate.read_text())
    fig = figure(data)
    for suffix in ("png", "pdf"):
        fig.savefig(args.destination.with_suffix(f".{suffix}"), dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
