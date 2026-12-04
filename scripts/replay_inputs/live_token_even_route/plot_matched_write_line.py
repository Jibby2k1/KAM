"""Draw the perpendicular-axis example checked in MatchedWriteLine.lean."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np


INK = "#1b2b35"
MUTED = "#4d5d67"
GUIDE = "#dce5e9"
RESULT = "#3a5874"
DISPLACEMENT = "#03766b"
ALLOWED = "#80508e"
TRUE = "#a64922"


def draw(output):
    base = np.array([1., 0.])
    displacement = np.array([1., 0.])
    direction = np.array([0., 1.])
    true_tip = base + displacement
    allowed_tips = (base + direction, base - direction)
    result_square = float(true_tip @ true_tip)
    permitted_square, second_square = (float(tip @ tip) for tip in allowed_tips)
    radius = float(np.linalg.norm(displacement))
    assert np.linalg.norm(direction) == 1 and permitted_square == second_square
    mismatch = abs(result_square - permitted_square)

    style = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
    with plt.rc_context(style):
        figure = plt.figure(figsize=(6.6, 5.5), facecolor="white")
        axis = figure.add_axes((.075, .199, .855, .658))
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(-2.19, 2.89)
        axis.set_ylim(-2.13, 2.13)
        axis.spines[:].set_visible(False)
        axis.set_xticks((-2, -1, 0, 1, 2))
        axis.set_yticks((-2, -1, 0, 1, 2))
        axis.tick_params(axis="both", labelcolor=MUTED, labelsize=8.4, length=0, pad=2)
        axis.axhline(0, color=GUIDE, linewidth=.9, zorder=0)
        axis.axvline(0, color=GUIDE, linewidth=.9, zorder=0)

        result_dash = (0, (4.2, 2.7))
        allowed_dash = (0, (4.4, 2.1, 1.0, 2.1))
        axis.add_patch(Circle((0, 0), result_square**.5, fill=False, color=RESULT,
                              linestyle=result_dash, linewidth=1.7, zorder=1))
        axis.add_patch(Circle(base, radius, fill=False, color=DISPLACEMENT, linewidth=2., zorder=2))
        axis.axvline(base[0], color=ALLOWED, linestyle=allowed_dash, linewidth=1.35, zorder=1)

        def arrow(end, color, width):
            axis.add_patch(FancyArrowPatch(base, end, arrowstyle="-|>", mutation_scale=10,
                                           shrinkA=4.8, shrinkB=5.4, color=color, linewidth=width, zorder=4))

        arrow(true_tip, TRUE, 1.65)
        for tip in allowed_tips:
            arrow(tip, ALLOWED, 1.2)

        axis.scatter([0], [0], s=15, color=MUTED, zorder=5)
        axis.scatter(*base, s=39, facecolor=DISPLACEMENT, edgecolor="white", linewidth=.8, zorder=5)
        axis.scatter(*np.asarray(allowed_tips).T, s=44, facecolor=ALLOWED, edgecolor="white",
                     linewidth=.85, zorder=5)
        axis.scatter(*true_tip, s=61, marker="D", facecolor=TRUE, edgecolor="white", linewidth=.9, zorder=5)
        axis.annotate(r"$0$", (0, 0), xytext=(-9, -11), textcoords="offset points", color=MUTED, fontsize=9)
        axis.annotate(r"$b$", base, xytext=(-14, -13), textcoords="offset points", color=DISPLACEMENT, fontsize=10.5)
        axis.annotate(r"$d$", (1.50, 0), xytext=(-1, 7), textcoords="offset points", color=TRUE, fontsize=11)
        axis.annotate(r"$b+u=(1,1)$", allowed_tips[0], xytext=(-8, 10), textcoords="offset points",
                      ha="right", color=ALLOWED, fontsize=10)
        axis.annotate(r"$b-u=(1,-1)$", allowed_tips[1], xytext=(-8, -15), textcoords="offset points",
                      ha="right", color=ALLOWED, fontsize=10)
        axis.annotate(r"$b+d=(2,0)$", true_tip, xytext=(10, 1), textcoords="offset points",
                      va="center", color=TRUE, fontsize=10)

        figure.text(.061, .952, "Equal displacement, different result norm", fontsize=16.7,
                    fontweight="bold", va="top", color=INK)
        figure.text(.061, .902, r"Base $b=(1,0)$, true displacement $d=(1,0)$, allowed unit direction $u=(0,1)$",
                    fontsize=9.3, color=MUTED, va="top")
        figure.legend(handles=(
            Line2D([], [], color=DISPLACEMENT, linewidth=2, label="Equal displacement norm"),
            Line2D([], [], color=RESULT, linestyle=result_dash, linewidth=1.7, label="Equal result norm"),
            Line2D([], [], color=ALLOWED, linestyle=allowed_dash, linewidth=1.35, label="Allowed line"),
        ), bbox_to_anchor=(.054, .164), loc="upper left", ncols=3, frameon=False, fontsize=8.9,
            labelcolor=MUTED, handlelength=2.65, columnspacing=1.35)
        figure.text(.061, .057, "Squared result-norm mismatch  "
                    + rf"$|\,\|b\pm u\|^2-\|b+d\|^2\,|=|{permitted_square:g}-{result_square:g}|={mismatch:g}$",
                    fontsize=11.0, color=INK)

        try:
            figure.savefig(output.with_suffix(".png"), dpi=300,
                           metadata={"Description": "Euclidean example from MatchedWriteLine.lean"})
            figure.savefig(output.with_suffix(".pdf"),
                           metadata={"Title": "Equal displacement, different result norm",
                                     "CreationDate": None, "ModDate": None})
        finally:
            plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[3] / "docs/demo/media/matched-write-line"
    parser.add_argument("--output", type=Path, default=default)
    draw(parser.parse_args().output)


if __name__ == "__main__":
    main()
