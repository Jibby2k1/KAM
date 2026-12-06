"""Plot the exact two-dimensional address-score witness."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

COLORS = {"query": "#4a5968", "A": "#107b78", "B": "#a45131"}


def cosine(x, y):
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))


def plot(path):
    q = np.array([2., 1.])
    a = np.array([1., 0.])
    b = np.array([.6, .8])
    reflection = np.array([[3., 4.], [4., -3.]]) / 5
    np.testing.assert_allclose(reflection.T @ reflection, np.eye(2), atol=1e-14)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), layout=None, facecolor="#f6f7f3")
    fig.subplots_adjust(left=.07, right=.95, bottom=.25, top=.79, wspace=.36)
    fig.text(.07, .93, "Same dot geometry, opposite nonlinear ranking", fontsize=21, weight="bold",
             color="#213346")
    fig.text(.07, .863, "Reflect the query and both keys across the query direction.",
             fontsize=12, color="#4a5968")
    for i, (ax, transform) in enumerate(zip(axes, (np.eye(2), reflection), strict=True)):
        tx, ta, tb = (transform @ v for v in (q, a, b))
        ax.set_facecolor("#f6f7f3")
        ax.set(aspect="equal", xlim=(-.12, 1.16), ylim=(-.14, 1.02))
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MultipleLocator(.25))
        ax.yaxis.set_major_locator(MultipleLocator(.25))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(length=0)
        ax.grid(color="#dde4e1", linewidth=.8)
        ax.axhline(0, color="#c5d0ce", linewidth=1.1)
        ax.axvline(0, color="#c5d0ce", linewidth=1.1)
        ax.set_title(("Original coordinates", "After the common reflection")[i],
                     loc="left", color="#213346", fontsize=14, weight="semibold", pad=10)
        for name, v in zip(("query", "A", "B"), (tx, ta, tb), strict=True):
            u = v / np.linalg.norm(v)
            color = COLORS[name]
            ax.annotate("", xy=u, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=2.8, color=color))
            offset = {"query": (-.19, .10), "A": (-.025, .075), "B": (-.025, .075)}[name]
            ax.text(*(u + np.asarray(offset)), name, color=color, fontsize=12, weight="bold")
        invariants = [cosine(tx, k) for k in (ta, tb)]
        np.testing.assert_allclose(invariants, [2 / np.sqrt(5)] * 2, atol=1e-14)
        nonlinear = [cosine(tx, k) + cosine(tx**2, k**2) / 4 for k in (ta, tb)]
        assert np.sign(nonlinear[0] - nonlinear[1]) == (1 if i == 0 else -1)
        ax.text(.02, -.16, f"Cosine             A = B = {invariants[0]:.4f}", transform=ax.transAxes,
                fontsize=12, color="#334c63")
        ax.text(.02, -.28, f"Cosine + product    A {nonlinear[0]:.4f}    B {nonlinear[1]:.4f}",
                transform=ax.transAxes, fontsize=11, color=COLORS[("A", "B")[i]], weight="bold")
    fig.text(.07, .022, "Arrows show directions. The example uses the exact scoring formula in real arithmetic.",
             fontsize=9, color="#4a5968")
    fig.savefig(path, dpi=165)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
