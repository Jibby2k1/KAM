"""Illustrate two receiver paths from the same probability distribution."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG = "#f7f8f4"
INK = "#243a4b"
FACTORIZED = "#177c70"
MIXTURE = "#9f5438"
VERTICES = np.array([[-.5, 0], [.5, 0], [0, np.sqrt(3)/2]])


def plot(out):
    lexical = np.array([.36, .24, .40])
    expert = np.array([.10, .25, .65])
    start_gate = .25
    start = (1-start_gate)*lexical + start_gate*expert
    mass = np.linspace(start[-1], .60, 100)
    gate = (mass - lexical[-1])/(expert[-1] - lexical[-1])
    mixture = (1-gate[:, None])*lexical + gate[:, None]*expert
    factorized = np.c_[(1-mass[:, None])*(start[:2]/start[:2].sum()), mass]
    np.testing.assert_allclose(mixture[:, 2], factorized[:, 2])
    for path in (mixture, factorized):
        np.testing.assert_allclose(path.sum(axis=1), 1)
        np.testing.assert_allclose(path[0], start)
    np.testing.assert_allclose(factorized[:, 0]/factorized[:, 1], start[0]/start[1])

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.45), facecolor=BG)
    fig.subplots_adjust(left=.065, right=.955, top=.744, bottom=.205, wspace=.30)
    fig.text(.066, .93, "Two ways to give the shortlist more probability",
             fontsize=18, color=INK, weight="bold")
    fig.text(.066, .86, "The decoder, shortlist and starting distribution are fixed in this worked example.",
             fontsize=10.7, color=INK)
    a, b = axes
    a.set_title("Probability simplex", loc="left", color=INK, weight="bold")
    a.plot(*VERTICES[[0, 1, 2, 0]].T, color="#8aa2a2", lw=1.2)
    for level in (.2, .4, .6, .8):
        line = np.array([[1-level, 0, level], [0, 1-level, level]]) @ VERTICES
        a.plot(*line.T, lw=.8, color="#92aaa8" if level == .6 else "#dce8e3",
               ls="--" if level == .6 else "-")
    a.text(.31, .53, "60% shortlist\nprobability", fontsize=9, va="center", color=INK)
    a.text(0, .91, "Shortlist", ha="center", color=INK, fontsize=10)
    a.text(-.49, -.070, "Outside A", ha="center", color=INK, fontsize=10)
    a.text(.49, -.070, "Outside B", ha="center", color=INK, fontsize=10)
    for path, color in ((factorized, FACTORIZED), (mixture, MIXTURE)):
        coords = path @ VERTICES
        a.plot(*coords.T, color=color, lw=3)
        a.scatter(*coords[-1], color=color, s=33)
        odds = path[:, 0]/path[:, 1]
        b.plot(mass*100, odds, color=color, lw=2.5)
        b.scatter(mass[-1]*100, odds[-1], color=color, s=33)
        b.text(60.35, odds[-1], f"{odds[-1]:.2f}", va="center", color=color, fontsize=10)
    a.scatter(*(start @ VERTICES), color=INK, s=32, zorder=4)
    a.set_aspect("equal")
    a.set_xlim(-.67, .67)
    a.set_ylim(-.10, .95)
    a.axis("off")
    b.scatter(mass[0]*100, start[0]/start[1], color=INK, s=32, zorder=4)
    b.axhline(1, color="#a7b9b2", lw=1, ls="--")
    b.set_title("Relative odds outside the shortlist", loc="left", color=INK, weight="bold")
    b.set(xlabel="Shortlist probability (%)", ylabel="Probability of A / probability of B",
          xlim=(45.4, 62.7), ylim=(.49, 1.34))
    b.set_facecolor(BG)
    b.spines[["top", "right"]].set_visible(False)
    b.grid(axis="y", color="#dce8e3", lw=.8)
    b.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=c, lw=2.5, label=l)
               for c, l in ((FACTORIZED, "Factorized correction"), (MIXTURE, "Global mixture"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .04),
               ncols=2, frameon=False, fontsize=10)
    fig.savefig(out, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    plot(p.parse_args().output)
