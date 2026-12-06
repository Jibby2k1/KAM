"""Plot held pretraining trajectories with shared exposure and exact denominator."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = {
    "positive": ("Correct labels", "#167982", "-"),
    "dot": ("Dot", "#373c5d", "-"),
    "sham": ("Shifted labels", "#b95b38", "--"),
    "wider_lexical": ("Wider lexical", "#60509b", "-"),
    "short": ("Short dense", "#8b969d", ":"),
    "wide": ("Wide dense", "#45484c", ":"),
}


def plot(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, sharex=True, figsize=(12.5, 6.4),
                             height_ratios=(1.1, 1))
    panels = (("native", "FineWeb-Edu"), ("book", "Books"), ("fr", "Federal Register"))
    for c, (role, name) in enumerate(panels):
        top, bottom = axes[:, c]
        steps = summary["panels"][role]["fixed_age"]
        marks = sorted(steps, key=int)
        tokens = np.array([float(mark) for mark in marks]) * 1024 / 1e6
        top.set_title(name, loc="left", weight="semibold")
        for arm, (label, color, style) in ARMS.items():
            loss = [steps[m]["metrics"][arm]["nll"] for m in marks]
            top.plot(tokens, loss, style, color=color, marker="o", ms=3, lw=1.55, label=label)
            recovery = [steps[m]["metrics"][arm]["recovery"] for m in marks]
            if all(x is not None for x in recovery) and arm not in {"short", "wide"}:
                bottom.plot(tokens, 100*np.array(recovery), style, color=color, marker="o",
                            ms=3, lw=1.55)
        for ax in (top, bottom):
            ax.grid(alpha=.19)
            ax.set_axisbelow(True)
        bottom.set_xlabel("Supervised training tokens (millions)")
    axes[0, 0].set_ylabel("Next-token NLL (nats)")
    axes[1, 0].set_ylabel("Eligible misses recovered (%)")
    fig.suptitle("What improves as the reader and decoder learn together", y=.98,
                 fontsize=16, fontweight="semibold")
    fig.text(.5, .922,
             "Means over three paired seeds. Address recovery is shown for memory arms.",
             ha="center", color="#535b63")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.52, .022), ncol=6, frameon=False)
    fig.subplots_adjust(left=.082, right=.982, top=.83, bottom=.164, hspace=.32, wspace=.26)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
