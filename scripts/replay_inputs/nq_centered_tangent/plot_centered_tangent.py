"""Draw the original and centered donor geometry. No experimental inputs."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#193343"
MUTED = "#496574"
GRID = "#D2E2E9"
BLUE = "#2260A0"
GREEN = "#167667"
ORANGE = "#A34825"
TAG = "#234E69"


def text(ax, xy, message, **kwargs):
    style = {"color": INK, "fontsize": 13, "va": "center", **kwargs}
    ax.text(*xy, message, **style)


def vector(ax, start, end, color, thickness=1.8, dash="-", zorder=4):
    ax.annotate("", xy=end, xytext=start, zorder=zorder,
                arrowprops={"arrowstyle": "-|>", "linewidth": thickness,
                            "color": color, "linestyle": dash, "shrinkA": 0,
                            "shrinkB": 0, "mutation_scale": 13})


def point(ax, xy, color, size=30):
    ax.scatter(*xy, color=color, s=size, edgecolor="white", zorder=5)


def angle(ax, center, start, stop, radius, color):
    t = np.linspace(start, stop, 50)
    xy = np.asarray(center)[:, None] + radius * np.array([np.cos(t), np.sin(t)])
    ax.plot(*xy, color=color, alpha=0.85, linewidth=1.2)


def draw_donor_rays(ax):
    origin = np.array([-1.40, 0.0])
    stock = np.array([0.24, 0.0])
    dose = 0.94
    sham_angle = .62
    removed_angle = 2.11
    sham = stock + dose * np.array([np.cos(sham_angle), np.sin(sham_angle)])
    removed = stock + dose * np.array([np.cos(removed_angle), np.sin(removed_angle)])
    ax.axhline(0.0, color=GRID, zorder=0)
    ax.add_patch(plt.Circle(stock, dose, fill=False, ec=GRID, ls="--", lw=1.05))
    vector(ax, origin, stock, TAG)
    vector(ax, stock, sham, GREEN)
    vector(ax, stock, removed, ORANGE)
    point(ax, origin, TAG)
    point(ax, stock, TAG)
    point(ax, sham, GREEN)
    point(ax, removed, ORANGE)
    angle(ax, stock, 0, sham_angle, .30, GREEN)
    angle(ax, stock, 0, removed_angle, .22, ORANGE)
    text(ax, (-.61, -.19), r"intact state $r_I$", ha="center", fontsize=11)
    text(ax, (1.11, .62), "sham donor ray", color=GREEN, fontsize=11)
    text(ax, (-.32, 1.00), "removal donor ray", color=ORANGE, fontsize=11, ha="center")
    text(ax, (.87, -.27), "same dose", color=MUTED, fontsize=10, ha="center")
    text(ax, (-1.39, -1.16), "Matching distance can leave a radial mismatch.", color=MUTED, fontsize=11)


def draw_tangent_pairs(ax):
    origin = np.array([-1.4, 0.0])
    stock = np.array([.24, 0.0])
    # This is a projected view of the plane orthogonal to the intact state.
    # Representative screen directions for its orthonormal evidence/sham axes.
    evidence = np.array([.31, .91])
    sham = np.array([.48, -.20])
    t = np.linspace(0, 2 * np.pi, 160)
    perimeter = stock[:, None] + evidence[:, None] * np.cos(t) + sham[:, None] * np.sin(t)
    ax.fill(*perimeter, color="#EBF4F6", ec="#ACCDD5", lw=1.25)
    ax.axhline(0, color=GRID, zorder=0)
    vector(ax, origin, stock, TAG)
    for sign in (1, -1):
        vector(ax, stock, stock + sign * evidence, BLUE)
        vector(ax, stock, stock + sign * sham, GREEN)
        point(ax, stock + sign * evidence, BLUE)
        point(ax, stock + sign * sham, GREEN)
    point(ax, origin, TAG)
    point(ax, stock, TAG)
    text(ax, (-.60, -.19), r"intact state $r_I$", ha="center", fontsize=11)
    text(ax, (.62, .93), r"$+dv$", color=BLUE, fontsize=13)
    text(ax, (-.18, -.94), r"$-dv$", color=BLUE, fontsize=13, ha="right")
    text(ax, (.82, -.22), r"$+dz$", color=GREEN, fontsize=13)
    text(ax, (-.26, .36), r"$-dz$", color=GREEN, fontsize=13, ha="right")
    text(ax, (-1.39, -1.16), "All four displacements have zero radial component.", color=MUTED, fontsize=11)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    args.prefix.parent.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.65))
    for ax in axes:
        ax.set_xlim(-1.55, 2.06)
        ax.set_ylim(-1.27, 1.19)
        ax.set_aspect("equal")
        ax.axis("off")
    draw_donor_rays(axes[0])
    draw_tangent_pairs(axes[1])
    fig.text(.065, .89, "Two donor rays", color=INK, fontsize=16, weight="bold")
    fig.text(.525, .89, "One intact state, four tangent edits", color=INK, fontsize=16, weight="bold")
    fig.text(.065, .095, "Schematic. The right panel projects the tangent plane into the page.", color=MUTED, fontsize=9.5)
    fig.subplots_adjust(left=.060, right=.986, top=.845, bottom=.17, wspace=.065)
    moment = datetime(2026, 12, 4, tzinfo=timezone.utc)
    fig.savefig(args.prefix.with_suffix(".png"), dpi=250, metadata={"Software": "Matplotlib"})
    fig.savefig(args.prefix.with_suffix(".pdf"), metadata={"Creator": "Matplotlib",
                "CreationDate": moment, "ModDate": moment})


if __name__ == "__main__":
    main()
