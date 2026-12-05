"""Draw the checked terminal crossings and the time contrast."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TEAL, ORANGE, INK, GRAY = "#007c87", "#bc4a21", "#182e43", "#657386"


def plot(record, path):
    cohort = record["results"]["unlinked"]
    ages = record["ages"]
    kinds = record["effects"]
    gold = record["metrics"].index("gold_margin")
    strict = record["metrics"].index("strict_both_orders")
    fig, (cross, time) = plt.subplots(2, 3, figsize=(12, 7.65), gridspec_kw={"height_ratios": [1.16, 1]})
    fig.subplots_adjust(left=.09, right=.96, bottom=.14, top=.83, wspace=.42, hspace=.64)
    fig.text(.07, .962, "What does the last adapter write do to the answer?", color=INK,
             va="top", fontsize=18, weight="bold")
    fig.text(.07, .907, f"{cohort['families']} unlinked 2Wiki families, two option orders, and three paired fits.",
             color=GRAY, va="top", fontsize=10)
    levels = [cohort["ages"][str(t)]["cells"] for t in ages]
    low = min(np.asarray(d["pointwise_95"])[gold].min() for d in levels)
    high = max(np.asarray(d["pointwise_95"])[gold].max() for d in levels)
    pad = (high - low) * .12
    if pad == 0:
        pad = .1
    for axis, age, data in zip(cross[:2], ages, levels, strict=True):
        values = np.asarray(data["mean"])[gold]
        limits = np.asarray(data["pointwise_95"])[gold]
        for j, (name, color) in enumerate((("Linear recipient", TEAL), ("SiLU recipient", ORANGE))):
            axis.plot([0, 1], values[j], marker="o", lw=1.75, color=color, label=name)
            axis.vlines([0, 1], limits[j, :, 0], limits[j, :, 1], color=color, lw=1.5)
        axis.set(title=f"Update {age} · cross the write", ylabel="Correct-answer margin (logits)",
                 xlabel="Write donor", xticks=[0, 1], xticklabels=["Linear", "SiLU"],
                 xlim=(-.18, 1.18), ylim=(low - pad, high + pad))
        if age == ages[0]:
            axis.legend(frameon=False, fontsize=8)

    axis = cross[2]
    end = np.asarray(levels[-1]["mean"])[strict] * 100
    image = axis.imshow(end, cmap="PuBu", vmin=0, vmax=100)
    axis.set(title=f"Update {ages[-1]} · both orders correct", xlabel="Write donor", ylabel="Recipient residual",
             xticks=[0, 1], yticks=[0, 1], xticklabels=["Linear", "SiLU"], yticklabels=["Linear", "SiLU"])
    for (i, j), value in np.ndenumerate(end):
        axis.text(j, i, f"{value:.2f}%", ha="center", va="center", color="white" if value > 58 else INK)
    image.set_clim(0, 100)

    chosen = ["write", "recipient", "stock"]
    labels = ["Write", "Recipient", "Stock gap"]
    for ax, metric, xlabel in zip(time, ("gold_margin", "order_half_gap", "strict_both_orders"),
                                   ("Signed answer margin (logits)", "Order half-gap (logits)", "Both orders correct (pp)"), strict=True):
        row = record["metrics"].index(metric)
        data = cohort["late_minus_early"]
        scale = 100 if metric == "strict_both_orders" else 1
        for y, (key, color) in enumerate(zip(chosen, (ORANGE, TEAL, GRAY), strict=True)):
            col = kinds.index(key)
            lo, hi = (scale * v for v in data["pointwise_95"][row][col])
            mean = scale * data["mean"][row][col]
            ax.hlines(y, lo, hi, color=color, lw=2.2)
            ax.scatter(mean, y, color=color, s=30, zorder=2)
        ax.axvline(0, color=INK, lw=.7)
        ax.set(title="Change from update 64 to 256", xlabel=xlabel, yticks=range(3), yticklabels=labels)
        ax.invert_yaxis()
    for ax in [*cross[:2], *time]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.07, .055, "The recipient supplies everything before the last adapter write. Error bars resample whole questions with the three fits fixed.",
             color=GRAY, fontsize=8.8)
    for extension in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + extension), dpi=170,
                    metadata={"CreationDate": None} if extension == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("figure", type=Path)
    args = p.parse_args()
    plot(json.loads(args.receipt.read_bytes()), args.figure)
