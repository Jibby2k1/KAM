"""Plot the exact two-dimensional score fixture, independent of learned weights."""
from pathlib import Path
from argparse import ArgumentParser
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def score_map(vector):
    value = vector / (1 + np.exp(-vector))
    return value * (np.linalg.norm(vector, axis=-1, keepdims=True) /
                    np.linalg.norm(value, axis=-1, keepdims=True))


angle = np.linspace(-180, 180, 1201)
radians = np.deg2rad(angle)
queries = math.sqrt(2) * np.column_stack((np.cos(radians), np.sin(radians)))
keys = np.array([[1., 1.], [-1., -1.]])
marked = np.array([[1., -1.], [-1., 1.]])
identity_margin = queries @ (keys[0] - keys[1])
nonlinear_margin = score_map(queries) @ (score_map(keys)[0] - score_map(keys)[1])
marked_margin = score_map(marked) @ (score_map(keys)[0] - score_map(keys)[1])
assert np.allclose(marked_margin, marked_margin[0]) and marked_margin[0] > 0

ink, gray, orange, teal = "#16243a", "#476080", "#bd4a30", "#168375"
fig = plt.figure(figsize=(10.6, 6.3), layout="constrained", facecolor="white")
grid = fig.add_gridspec(2, 2, height_ratios=(1.3, 1), width_ratios=(1, 1))
fig.suptitle("Opposite queries can prefer the same key", x=.045, ha="left",
             fontsize=23, fontweight="bold", color=ink)
for col, (title, transform) in enumerate((("Identity features", lambda x: x),
                                          ("Norm-preserving SiLU features", score_map))):
    ax = fig.add_subplot(grid[0, col])
    for circle in [plt.Circle((0, 0), math.sqrt(2), fill=False, lw=1, ls="--", color="#b8c6d6")]:
        ax.add_patch(circle)
    ax.axvline(0, color="#dce4ed", lw=.8)
    ax.axhline(0, color="#dce4ed", lw=.8)
    ax.axline((0, 0), slope=-1, color="#9daec3", linestyle=":", lw=1.35)
    for (x, y), label, color, align in zip(transform(np.concatenate([keys, marked])),
                                         ("Key +", "Key −", "Query A", "Query B"),
                                         (orange, orange, teal, teal), ("left", "right", "left", "right")):
        ax.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops={"arrowstyle":"-|>", "color":color, "linewidth":2})
        if label == "Query B":
            align = "left" if col else "right"
        ax.annotate(label, (x, y), xytext=(5 if align == "left" else -5, 5),
                    textcoords="offset points", ha=align, fontsize=10, color=color)
    ax.set(xlim=(-1.8,1.8), ylim=(-1.57,1.64), aspect="equal", title=title)
    ax.set_axis_off()

ax = fig.add_subplot(grid[1, :])
ax.axhline(0, color="#b8c6d6", linewidth=1)
ax.plot(angle, identity_margin, color=gray, lw=2, label="Identity")
ax.plot(angle, nonlinear_margin, color=orange, lw=2.5, label="Norm-preserving SiLU")
for deg, text, m in zip((-45, 135), ("Query A", "Query B"), marked_margin):
    ax.vlines(deg, 0, m, lw=1, ls=":", color=teal)
    ax.scatter(deg, 0, color=gray, zorder=3)
    ax.scatter(deg, m, color=orange, zorder=3)
    ax.annotate(text, (deg, m), xytext=(5, 9), textcoords="offset points", color=teal, fontsize=10)
ax.set(xlim=(-180,180), xlabel="Original query angle (degrees)",
       ylabel="Score of Key + minus Key −", xticks=(-180,-135,-90,-45,0,45,90,135,180))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left", ncols=2)
parser = ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
out = parser.parse_args().out
fig.savefig(out, dpi=170, facecolor="white")
print(out)
