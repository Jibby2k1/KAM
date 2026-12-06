"""Show how body and readout changes compose into the held likelihood gain."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KEYS = ("body", "lexical_read", "geometric_read")
NAMES = ("Decoder with memory bypassed", "Lexical read", "Geometric read")
COLORS = ("#257e85", "#cd7438", "#7161ad")
PANELS = (("native", "FineWeb-Edu"), ("book", "Books"), ("fr", "Federal Register"))
CONTROLS = (("dot", "Dot"), ("sham", "Shifted labels"), ("wider_lexical", "Wider lexical"))


def draw(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(11.2, 3.5))
    for ax, (role, title) in zip(axes, PANELS, strict=True):
        contrasts = summary["panels"][role]["fixed_age"]["8192"]["contrasts"]
        for i, (control, label) in enumerate(CONTROLS):
            row = contrasts[control]
            endpoint = 0.
            for stage, (key, color) in enumerate(zip(KEYS, COLORS, strict=True)):
                value = row[key]["mean"]
                y = i + (stage - 1) * .15
                ax.annotate("", (endpoint + value, y), (endpoint, y),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=2,
                                            mutation_scale=7, shrinkA=0., shrinkB=0.))
                endpoint += value
            gain = row["likelihood"]
            assert np.isclose(endpoint, gain["mean"], rtol=0, atol=1e-10)
            y = i + .29
            alo, ahi = gain["source_seed_ci"]
            ax.hlines(y, alo, ahi, color="#1a2531", lw=1.2)
            ax.scatter(endpoint, y, color="#1a2531", s=17, zorder=4)
        ax.axvline(0., color="#858b91", linewidth=.85)
        ax.grid(axis="x", alpha=.16)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_yticks(range(len(CONTROLS)), [label for _, label in CONTROLS])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("NLL reduction (nats per token)")
    axes[0].set_ylim(len(CONTROLS) - .48, -.34)
    fig.suptitle("Correct labels change the decoder as well as retrieval", fontsize=15, weight="bold", y=.96)
    handles = [plt.Line2D([0], [0], color=c, lw=2.5) for c in COLORS]
    handles.append(plt.Line2D([0], [0], color="#1a2531", marker="o", ms=4))
    fig.legend(handles, [*NAMES, "Total with paired 95% interval"], loc="lower center",
               bbox_to_anchor=(.55, .035), ncol=4, frameon=False)
    fig.subplots_adjust(left=.13, right=.985, top=.79, bottom=.26, wspace=.16)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.summary.read_text()), args.out)
