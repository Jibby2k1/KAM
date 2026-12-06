"""Visualize paired held likelihood contrasts and sealed validation trajectories."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ARM_LABELS = {"dot-nll": "Cosine · NLL", "dot-correct": "Cosine · correct",
              "dot-rotated": "Cosine · rotated", "product-nll": "Product · NLL",
              "product-correct": "Product · correct", "product-rotated": "Product · rotated"}
CONTRAST_LABELS = {
    "dot-correct vs dot-nll": "Cosine · correct vs NLL",
    "dot-correct vs dot-rotated": "Cosine · correct vs rotated",
    "product-correct vs product-nll": "Product · correct vs NLL",
    "product-correct vs product-rotated": "Product · correct vs rotated",
    "product-correct vs dot-correct": "Product vs cosine · correct labels",
}
COLORS = {"nll": "#576f88", "correct": "#138276", "rotated": "#a65532"}
ROLES = {"web": ("FineWeb-Edu", "#265b89"), "policy": ("Environment reports", "#a05234")}
INK = "#22364b"
STEPS = (0, 16, 32, 64, 128, 256, 512)


def held_plot(d, out):
    fig, ax = plt.subplots(figsize=(10.5, 5.1), facecolor="#f6f8f6")
    fig.subplots_adjust(left=.38, right=.96, top=.73, bottom=.19)
    fig.text(.07, .92, "Does a learned address improve held text?", color=INK, fontsize=19, weight="bold")
    fig.text(.07, .843, "Frozen SmolLM2-135M · paired host or report and seed intervals",
             color="#4b6172", fontsize=11)
    ax.set_facecolor("#f6f8f6")
    ax.axvline(0, color="#7b858c", linewidth=1)
    ax.axvline(d["primary_min_gain"], color="#d0dad6", linewidth=1.2, linestyle="--")
    ax.grid(axis="y", color="#e0e8e2", linewidth=.7)
    ax.set_axisbelow(True)
    names = tuple(CONTRAST_LABELS)
    slots = np.arange(len(names))[::-1]
    handles = []
    for (role, (label, color)), offset in zip(ROLES.items(), (.14, -.14), strict=True):
        values = d["roles"][role]["contrasts"]
        handles.append(Line2D([], [], marker="o", color=color, lw=1.2, label=label))
        for name, y in zip(names, slots + offset, strict=True):
            row = values[name]
            lo, hi = row["interval"]
            gain = row["gain"]
            ax.hlines(y, lo, hi, color=color, linewidth=2, zorder=3)
            ax.scatter([gain], [y], color=color, s=37, zorder=4)
    ax.set_yticks(slots, labels=list(CONTRAST_LABELS.values()), color=INK)
    ax.set_xlabel("Gain in nats per token  ·  positive favors the first arm", color=INK)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.spines[["top","right","left"]].set_visible(False)
    fig.legend(handles=handles, frameon=False, loc="lower center",
               bbox_to_anchor=(.65, .035), ncols=2)
    fig.savefig(out, dpi=165)
    plt.close(fig)


def trace_plot(d, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), sharex=True, sharey="row",
                             layout=None, facecolor="#f6f8f6")
    fig.subplots_adjust(left=.11, right=.96, top=.80, bottom=.16, wspace=.28, hspace=.29)
    fig.text(.08, .934, "Learning to retrieve and learning to predict", color=INK, fontsize=21, weight="bold")
    fig.text(.08, .871, "SmolLM2 validation text · mean and range across three paired seeds",
             color="#4b6172", fontsize=11)
    x = np.arange(len(STEPS))
    for index, name in enumerate(("dot", "product")):
        for label, color in COLORS.items():
            rows = d[f"{name}-{label}"]
            assert len(rows) == 3 and all(tuple(r["step"] for r in row) == STEPS for row in rows)
            nll = np.array([[r["nll"] for r in row] for row in rows])
            recovery = np.array([[r["recovered"] / r["eligible"] for r in row] for row in rows])
            for ax, values in zip(axes[:, index], (100 * (recovery - recovery[:, :1]),
                                                  1000 * (nll[:, :1] - nll)), strict=True):
                ax.fill_between(x, values.min(0), values.max(0), color=color, alpha=.1)
                ax.plot(x, values.mean(0), marker="o", markersize=3.5, linewidth=2, color=color)
        axes[0, index].set_title(("Cosine", "Cosine + squared-coordinate term")[index],
                                 loc="left", color=INK, weight="bold")
    for ax in axes.flat:
        ax.set_facecolor("#f6f8f6")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", color="#dce6e2", linewidth=.8)
        ax.axhline(0, color="#879392", linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_xticks(x, labels=[str(v) for v in STEPS])
    axes[0, 0].set_ylabel("Eligible recovery gain (pp)", color=INK)
    axes[1, 0].set_ylabel("NLL gain (millinats/token)", color=INK)
    for ax in axes[1]:
        ax.set_xlabel("Training step (checkpoints equally spaced in plot)", color=INK)
    handles = [Line2D([], [], marker="o", color=c, label=label)
               for c, label in zip(COLORS.values(), ("Ordinary NLL", "Correct labels", "Rotated labels"), strict=True)]
    fig.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(.5, .028), ncols=3)
    fig.savefig(out, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("held", "trace"))
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    {"held": held_plot, "trace": trace_plot}[args.kind](json.loads(args.source.read_text()), args.output)
