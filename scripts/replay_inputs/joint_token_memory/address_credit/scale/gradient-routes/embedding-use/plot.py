"""Show which trained modules retain compatibility in the forward hybrids."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def plot(data, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.7), sharey=True)
    panels = (("validation", "Native validation"), ("book", "Books"), ("fr", "Federal Register"))
    columns = ((0, 0), (0, 1), (1, 0), (1, 1))
    for ax, (role, caption) in zip(axes, panels, strict=True):
        info = data["panels"][role]["nll"]
        matrix = np.asarray([[info[f"{i}{block}{o}"] for i, o in columns] for block in range(2)])
        image = ax.imshow(matrix, cmap="YlOrRd", vmin=6.3, vmax=13.2)
        for j in range(2):
            for i in range(len(columns)):
                ax.text(i, j, f"{matrix[j, i]:.2f}", ha="center", va="center",
                        color="white" if matrix[j, i] > 10.7 else "#1e2932")
        ax.add_patch(Rectangle((-.47, -.45), .94, .9, fill=False, edgecolor="#137582", lw=2))
        ax.add_patch(Rectangle((2.53, .55), .94, .9, fill=False, edgecolor="#137582", lw=2))
        ax.set_title(caption, loc="left", weight="bold")
        ax.set_xticks(range(4), ("H / H", "H / K", "K / H", "K / K"))
        ax.set_xlabel("Input table / output table")
        ax.set_yticks(range(2), ("H blocks", "K blocks"))
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Next-token loss rises when trained components are mixed", y=.965,
                 fontsize=15, weight="bold")
    fig.text(.5, .83, "H updates the projections only. K also sends address gradients into the key embeddings.",
             ha="center", color="#4e5860")
    fig.text(.5, .14, "Teal outlines mark intact checkpoints. Lower next-token NLL is better.",
             ha="center", color="#4e5860")
    bar_ax = fig.add_axes([.35, .085, .30, .024])
    fig.colorbar(image, cax=bar_ax, orientation="horizontal", ticks=(6.5, 8, 10, 12, 13))
    fig.subplots_adjust(left=.09, right=.984, top=.77, bottom=.23, wspace=.22)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
