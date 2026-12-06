"""Render the formally checked two-positive address example."""
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np


def draw(output):
    # The wrong candidates all have weight one after rescaling by ten.
    # The contour illustration uses four wrong candidates and holds all four fixed.
    before = (1.1, .01)
    after = (.99, .98)
    x = np.linspace(0, 1.42, 340)
    y = np.linspace(0, 1.16, 320)
    a, b = np.meshgrid(x, y)
    mass = (a + b) / (a + b + 4)
    plt.rcParams.update({"font.size": 12, "text.color": "#172536", "axes.labelcolor": "#172536"})
    fig, ax = plt.subplots(figsize=(8, 6.1), layout="constrained")
    ax.fill_between([0, 1], 0, 1, color="#e6eff4", linewidth=0)
    levels = [.10, .20, .30, .35]
    contour = ax.contour(a, b, mass, levels=levels, colors="#778d9b", linestyles="dotted")
    ax.clabel(contour, fmt=lambda level: f"{level:.0%}", inline=True, fontsize=10)
    ax.plot([0, 1, 1], [1, 1, 0], color="#375d73", linewidth=1.8)
    ax.annotate("", xy=after, xytext=before,
                arrowprops=dict(arrowstyle="->", color="#43576b", linewidth=1.7, shrinkA=8, shrinkB=8))
    ax.scatter(*before, color="#167478", s=85, zorder=5, edgecolor="white")
    ax.scatter(*after, color="#a44c25", s=85, zorder=5, edgecolor="white")
    ax.annotate("Before\n22% correct mass\nOne correct candidate\nin top four",
                before, xytext=(1.23, .11), ha="center", fontsize=10, color="#115e64")
    ax.annotate("After\n33% correct mass\nNo correct candidate in top four",
                after, xytext=(.66, .76), ha="center", fontsize=10, color="#8c421c")
    ax.text(.055, .13, "Both correct weights\nunder the wrong-weight cutoff", color="#345367")
    ax.set(xlim=(0, 1.42), ylim=(0, 1.16), xlabel="Weight on correct candidate A",
           ylabel="Weight on correct candidate B", title="Higher correct mass can lose every hard address")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    draw(p.parse_args().output)
