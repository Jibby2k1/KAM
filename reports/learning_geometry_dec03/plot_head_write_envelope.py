"""Plot the exact same-bank joint write closure under equal scalar pooling."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BLUE = "#125960"
TEAL = "#a2dad0"
ORANGE = "#b84f30"
TEXT = "#183047"


def draw():
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 4.2), sharex=True, sharey=True)
    fig.patch.set_facecolor("#f8fbfd")
    fig.suptitle("Fixed pooling leaves gaps in the joint write", x=.08, y=.96,
                 ha="left", color=TEXT, fontsize=19, weight="semibold")
    b = np.linspace(-1, 1, 1601)
    for ax, count in zip(axes, (1, 2, 4), strict=True):
        f = np.mod(count * (1 + b) / 2, 1)
        lo = 2 * f * (1 - f) / count
        hi = 1 - np.abs(b)
        ax.set_facecolor("#f8fbfd")
        ax.fill_between(b, lo, hi, color=TEAL)
        ax.plot(b, hi, color=BLUE, lw=1.5)
        ax.plot(b, lo, color=BLUE, lw=2)
        ax.axhline(0, color="#7c91a1", lw=.9, zorder=1)
        ax.scatter(np.linspace(-1, 1, count+1), np.zeros(count+1), color=BLUE, s=24,
                   zorder=4, clip_on=False)
        example = 1-1/count
        gap = 1/(2*count)
        ax.vlines(example, 0, gap, linestyle="--", color=ORANGE, lw=2, zorder=3)
        ax.scatter([example], [0], facecolor="#f8fbfd", edgecolor=ORANGE, s=34, zorder=5)
        ax.text(example-.05, gap-.02, f"1/{2*count}", va="top", ha="right", fontsize=10,
                color=ORANGE, weight="semibold")
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#7c91a1")
        if count != 1:
            ax.spines["left"].set_visible(False)
        ax.set(xlim=(-1.1, 1.1), ylim=(-.045, 1.04), xticks=(-1, -.5, 0, .5, 1),
               yticks=(0, .25, .5, .75, 1))
        ax.tick_params(axis="both", colors=TEXT, length=0, labelsize=9)
        ax.set_title("1 head" if count == 1 else f"{count} equal heads",
                     loc="left", fontsize=12, color=TEXT, weight="semibold")
    axes[0].set_ylabel("Horizontal-key mass  s", color=TEXT)
    fig.supxlabel("Signed vertical-key mean  b", y=.13, color=TEXT, fontsize=11)
    fig.text(.08, .045, "Teal shows feasible writes in closure. Orange marks a sharp distance from a missing face target.",
             color=TEXT, fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, bottom=.23, top=.77, wspace=.22)
    fig.savefig(ROOT / "docs/demo/media/fixed-head-write-envelope.png", dpi=240,
                facecolor=fig.get_facecolor())
    fig.savefig(ROOT / "reports/learning_geometry_dec03/fixed-head-write-envelope.pdf",
                facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    draw()
