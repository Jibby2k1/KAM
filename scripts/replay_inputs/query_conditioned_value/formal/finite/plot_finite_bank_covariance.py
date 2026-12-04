#!/usr/bin/env python3
"""Draw the exact finite-bank covariance fixtures with vector marks throughout."""

from argparse import ArgumentParser
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import numpy as np


INK = "#14263a"
MUTED = "#4a5f73"
PALE = "#f4f6f9"
FENCE = "#cbd5e0"
BLUE = "#235a9e"
RUST = "#9a4e2a"
PALE_BLUE = "#eaf2fc"
ALT = "#8faeca"


def multiply(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def covariance(keys, values):
    keys = tuple(zip(*keys, strict=True))
    values = tuple(zip(*values, strict=True))
    n = len(keys[0])
    key_means = [Fraction(sum(column), n) for column in keys]
    value_means = [Fraction(sum(column), n) for column in values]
    return tuple(tuple(Fraction(multiply(a, b), n) - ma * mb for b, mb in zip(values, value_means, strict=True))
                 for a, ma in zip(keys, key_means, strict=True))


def exact_fixtures():
    keys = ((1, 0), (-1, 0))
    values = ((0, 1), (0, -1))
    original = covariance(keys, values)
    swapped = covariance(keys, values[::-1])
    assert original == ((0, 1), (0, 0)) and swapped == ((0, -1), (0, 0))
    assert all(sum(column) == 0 for bank in (keys, values) for column in zip(*bank, strict=True))
    # Projection chooses the first key coordinate and second value coordinate.
    assert tuple(multiply((1, 0), tuple(multiply(row, (0, 1)) for row in cov)) for cov in (original, swapped)) == (1, -1)
    assert all((cov[0][0], cov[1][1]) == (0, 0) for cov in (original, swapped))

    vertices = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1))
    assert tuple(map(sum, zip(*vertices, strict=True))) == (0, 0, 0)
    four = covariance(vertices, vertices)
    assert four == tuple(tuple(Fraction(1 + (i == j), 4) for j in range(3)) for i in range(3))
    basis = ((1, 1, 1), (1, -1, 0), (1, 1, -2))
    eigenvalues = (Fraction(1), Fraction(1, 4), Fraction(1, 4))
    assert all(multiply(vector, vector) > 0 for vector in basis)
    assert all(multiply(a, b) == 0 for a, b in combinations(basis, 2))
    for vector, eigenvalue in zip(basis, eigenvalues, strict=True):
        assert tuple(multiply(row, vector) for row in four) == tuple(eigenvalue * x for x in vector)
    return original, swapped, vertices, eigenvalues


def heatmap(ax, matrix):
    for i, row in enumerate(matrix):
        for j, entry in enumerate(row):
            fill = {0: PALE, 1: BLUE, -1: RUST}[entry]
            ax.add_patch(Rectangle((j, 1-i), 1, 1, facecolor=fill, edgecolor="white", linewidth=1.8))
            if i == j:
                ax.add_patch(Rectangle((j+.07, 1-i+.07), .86, .86, fill=False,
                                       edgecolor=MUTED, linewidth=.75, linestyle=(0, (2, 2))))
            label = {0: "0", 1: "+1", -1: "−1"}[entry]
            ax.text(j+.5, 1.5-i, label, ha="center", va="center", color=INK if entry == 0 else "white",
                    fontsize=13, fontweight="bold" if entry else "normal")
    ax.set(xlim=(0, 2), ylim=(0, 2), xticks=(.5, 1.5), yticks=(1.5, .5), aspect="equal")
    ax.set_xticklabels((r"$e_1$", r"$e_2$"))
    ax.set_yticklabels((r"$e_1$", r"$e_2$"))
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=3, labelsize=9, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)


def tetrahedron(ax, vertices):
    # Orthographic view. The plotted arrows indicate the three Cartesian axes.
    horizontal = np.array((1, -1, 0)) / np.sqrt(2)
    vertical = np.array((.38, .38, 1))
    vertical /= np.linalg.norm(vertical)
    projected = np.asarray(vertices) @ np.stack((horizontal, vertical)).T
    ax.add_patch(Polygon(projected[[0, 1, 3]], closed=True, facecolor=PALE_BLUE, edgecolor="none", zorder=0))
    for i, j in combinations(range(4), 2):
        line = projected[[i, j]]
        ax.plot(*line.T, color=ALT, lw=1, zorder=1)
    for point in projected[:3]:
        ax.annotate("", xy=.81*point, xytext=(0, 0), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=.72, mutation_scale=8))
    ax.scatter(*projected.T, color=BLUE, edgecolor="white", linewidth=.75, s=38, zorder=3)
    ax.scatter(0, 0, color="white", edgecolor=INK, linewidth=.9, s=18, zorder=4)
    ax.annotate("0", (0, 0), xytext=(7, -3), textcoords="offset points", fontsize=8, color=MUTED)
    offsets = ((7, 1), (-7, 1), (4, 8), (7, -1))
    labels = (r"$e_1$", r"$e_2$", r"$e_3$", r"$-\mathbf{1}$")
    for point, label, offset in zip(projected, labels, offsets, strict=True):
        ax.annotate(label, point, xytext=offset, textcoords="offset points", color=INK, fontsize=10,
                    va="center", ha="left" if offset[0] > 0 else "right")
    ax.set(xlim=(-1.0, 1.0), ylim=(-1.69, 1.16), aspect="equal")
    ax.axis("off")


def spectrum(ax, eigenvalues):
    heights = tuple(map(float, eigenvalues))
    ax.bar((0, 1, 2), heights, width=.60, color=(BLUE, ALT, ALT), zorder=3)
    for i, (height, label) in enumerate(zip(heights, ("1", "¼", "¼"), strict=True)):
        ax.text(i, height+.045, label, ha="center", va="bottom", fontsize=11, color=INK)
    ax.set(xlim=(-.6, 2.6), ylim=(0, 1.22), xticks=(0, 1, 2), yticks=(0, .25, .5, .75, 1))
    ax.set_xticklabels((r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$"))
    ax.set_yticklabels(("0", "", "½", "", "1"))
    ax.tick_params(axis="both", length=0, labelsize=9, colors=MUTED, pad=5)
    ax.grid(axis="y", color=FENCE, linewidth=.55, zorder=0)
    for name in ("left", "right", "top"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color(FENCE)


def make_figure(output):
    original, swapped, vertices, eigenvalues = exact_fixtures()
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": True,
                         "pdf.fonttype": 42, "axes.labelcolor": INK, "text.color": INK}):
        fig = plt.figure(figsize=(10.6, 4.18), facecolor="white")
        fig.add_artist(Line2D((.500, .500), (.110, .930), transform=fig.transFigure, color=FENCE, lw=.75))
        for x, tag, title in ((.042, "A", "An off-diagonal pairing"), (.535, "B", "Four records reach rank three")):
            fig.text(x, .905, tag, ha="left", va="center", fontsize=11, fontweight="bold", color=BLUE)
            fig.text(x+.025, .905, title, ha="left", va="center", fontsize=14, fontweight="bold")
        fig.text(.067, .811, r"Equal weights on $(+e_1,+e_2)$ and $(-e_1,-e_2)$", color=MUTED, fontsize=10)
        fig.text(.560, .811, r"Equal weights, with $k_i=v_i$ and mean zero", color=MUTED, fontsize=10)

        ax_l = fig.add_axes((.091, .284, .144, .360))
        ax_r = fig.add_axes((.304, .284, .144, .360))
        heatmap(ax_l, original)
        heatmap(ax_r, swapped)
        fig.text(.163, .714, r"Original $C=e_1e_2^\top$", color=INK, ha="center", fontsize=10)
        fig.text(.376, .714, r"Values swapped $C'=-C$", color=INK, ha="center", fontsize=10)
        fig.text(.269, .215, r"Rows are key coordinates. Columns are value coordinates.",
                 ha="center", color=MUTED, fontsize=8.6)
        fig.text(.269, .149, r"Both diagonals are zero. $e_1^\top C e_2=+1$ and $e_1^\top C' e_2=-1$.",
                 ha="center", fontsize=9.4)

        ax_t = fig.add_axes((.535, .263, .226, .464))
        ax_s = fig.add_axes((.791, .311, .161, .390))
        tetrahedron(ax_t, vertices)
        spectrum(ax_s, eigenvalues)
        fig.text(.871, .726, "Eigenvalues", color=INK, ha="center", fontsize=10)
        fig.text(.746, .149, r"$C=(I+\mathbf{1}\mathbf{1}^{\top})/4$ has three positive eigenvalues.",
                 ha="center", fontsize=9.4)
        fig.text(.042, .048, r"$C=\sum_i p_i(k_i-\bar{k})(v_i-\bar{v})^\top$",
                 color=MUTED, fontsize=9.4)
        metadata = "Exact examples of weighted finite-bank key–value covariance"
        fig.savefig(output / "finite-bank-covariance.png", dpi=240,
                    metadata={"Software": "Matplotlib", "Description": metadata})
        fig.savefig(output / "finite-bank-covariance.pdf",
                    metadata={"Title": metadata, "CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_figure(args.output)
