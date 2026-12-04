"""Create the checked three-level affine approximation figure."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()

    feature = np.array([0., 1., 3.])
    stock = np.array([.25, .50, .25])
    dose = .5
    mean = stock @ feature
    score = np.log1p(dose * (feature - mean))
    slope = (score[-1] - score[0]) / (feature[-1] - feature[0])
    chord = score[0] + slope * feature
    radius = (score[1] - chord[1]) / 2.
    if not np.allclose(score - (chord + radius), [-radius, radius, -radius], atol=1e-14, rtol=0):
        raise ValueError("The recorded discrete minimax score errors do not close")

    ink, gray, blue, amber = "#23364d", "#596b80", "#255e9b", "#aa4c22"
    feature_curve = np.linspace(0., 3., 120)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": ink,
        "axes.labelcolor": ink, "axes.facecolor": "white", "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(9.3, 5.1))
        fig.subplots_adjust(left=.13, right=.96, top=.735, bottom=.22)
        fig.text(.13, .908, "Three feature levels force a score gap", fontsize=21, weight="bold")
        fig.text(.13, .848, "Fixed evidence bank · log edit at dose 0.5 · one affine feature and a common offset", color=gray)
        ax.plot(feature_curve, np.log1p(dose * (feature_curve - mean)), color=blue, lw=2.,
                label="Exact log score edit")
        ax.plot(feature_curve, score[0] + slope * feature_curve + radius, color=amber, lw=2., ls="--",
                label="Best affine fit at the three levels")
        ax.scatter(feature, score, s=58, color=blue, zorder=5)
        ax.scatter(feature, chord + radius, s=51, color=amber, marker="s", zorder=5)
        for index, x in enumerate(feature):
            y1, y2 = sorted((score[index], chord[index] + radius))
            ax.vlines(x, y1, y2, color=gray, linewidth=1.3, zorder=4)
        ax.annotate(f"Minimum worst error  {radius:.4f}", xy=(1., score[1] - radius / 2),
                    xytext=(1.35, -.65), color=ink, fontsize=11,
                    arrowprops={"arrowstyle": "-", "color": gray})
        ax.legend(loc="upper left", frameon=False, fontsize=10)
        ax.set_xlabel("Feature value")
        ax.set_ylabel("Score shift")
        ax.set_xticks(feature)
        ax.set_xlim(-.17, 3.17)
        ax.set_ylim(-1.10, .90)
        ax.grid(axis="y", color="#e0e7ec", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(pad=7, length=0, labelcolor=ink)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#dbe4e9")
        fig.text(.13, .071, "Error changes sign across the three observed points. The plot concerns score space.", color=gray, size=10)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=185, metadata={"Software": "KAM research"})
    fig.savefig(args.output_prefix.with_suffix(".pdf"), metadata={"Creator": "KAM research", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
