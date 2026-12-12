"""Reproduce the checkpoint transfer figure from TRANSPORT.json.

Run python plot_transport.py, or python plot_transport.py INPUT --outdir DIR.
All error bars use stored paired intervals. No marginal errors are combined.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parent
INK, GRAY, LINE = "#122f43", "#4f687b", "#ccdce5"
TEAL, BLUE, RUST = "#00776b", "#315ca9", "#a5451f"
DARK, PALE = "#184960", "#edf4f8"
ROLES = {"diagnostic": "Web", "apnic": "APNIC", "datacite": "DataCite"}
STEPS = ("0", "8", "32", "128")
GRID = LinearSegmentedColormap.from_list(
    "loss_saved", ["#f0f5f8", "#c2e5e0", "#70cabc", "#258879", "#005249"])
NORM = Normalize(0, 10)
# The measured arms are alternatives. No recoveries are stacked.
ROWS = (("stale", "Loss from reuse", RUST, "D"),
        ("weights", "Change weights", DARK, "s"),
        ("scale", "Update scaling", TEAL, "o"),
        ("fullmap", "Map old scores", BLUE, "^"))
X, DX, WIDTH = .185, .268, .236


def check(condition, label):
    if not condition:
        raise ValueError(label)


def same(a, b, label):
    np.testing.assert_allclose(a, b, atol=2e-7, rtol=0, err_msg=label)


def verify(data):
    """Catch axis swaps, unit errors and accidental comparisons across rows."""
    check(data["exploratory"] is True and list(map(str, data["ages"])) == list(STEPS),
          "expected the exploratory four-checkpoint grid")
    check(data["seeds"] == [1101, 1102, 1103] and data["draws"] == 24000,
          "unexpected bootstrap design")

    def summary(s):
        lo, hi = s["interval"]
        check(np.isfinite([s["mean"], *s["seeds"], lo, hi]).all() and
              lo <= hi and len(s["seeds"]) == 3, "invalid paired summary")
        same(s["mean"], np.mean(s["seeds"]), "different seed weights")
        return np.array(s["seeds"])

    for role in ROLES:
        panel = data["panels"][role]
        grid = panel["grid"]
        for d in STEPS:
            ref = grid[d]["0"]["ppl"]
            for t in STEPS:
                cell = grid[d][t]
                v = cell["gain"]
                summary(v)
                same(1000 * np.log(ref / cell["ppl"]), v["mean"], "log loss from perplexity")
                same(cell["hit"] + cell["miss"], v["mean"], "support split")
                check(0 <= v["mean"] <= 10, "extend the heatmap range")
        last = [summary(grid[d]["128"]["gain"]) for d in ("0", "128")]
        same(last[1] - last[0], summary(panel["change"]), "last column difference")
        for key, src, dst in (("forward", "0", "128"), ("backward", "128", "0")):
            info = panel["directions"][key]
            total = summary(info["joint"])
            old = grid[dst][dst]["transfer"][src]
            same(total, summary(old["old"]), "transferred gate penalty")
            same(summary(info["arms"]["scale"]["excess"]), summary(old["adapt"]),
                 "scale-only penalty")
            for arm, *_ in ROWS:
                model = info["arms"][arm]
                gap = summary(model["excess"])
                rec = summary(model["recovered"])
                same(gap + rec, total, "excess plus recovery")
                check(model["passes"] == bool(max(gap) < 1 and model["excess"]["interval"][1] < 1),
                      "substitution test")
                lo, hi = model["excess" if arm == "stale" else "recovered"]["interval"]
                check(lo >= 0 and hi <= 110, "extend the interval axis")
                if arm == "stale":
                    same(gap, total, "reuse cost")
    check(all(data["panels"][r]["directions"]["forward"]["arms"]["fullmap"]["excess"]["interval"][1] >= 1
              for r in ROLES), "update the substitution conclusion")


def text(fig, x, y, s, size=11.5, color=GRAY, align="left", bold=False):
    fig.text(x, y, s, fontsize=size, ha=align, va="center", color=color,
             fontweight="bold" if bold else "normal")


def box(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y), w, h, fc=color, ec="none",
                             transform=fig.transFigure, zorder=-1))


def span(record, signed=False):
    def val(x):
        return (f"{x:+.2f}" if signed else f"{x:.2f}").replace("-", "−")
    lo, hi = record["interval"]
    return f"{val(record['mean'])}   [{val(lo)}, {val(hi)}]"


def heading(fig, y, letter, title):
    box(fig, .039, y-.014, .024, .028, INK)
    text(fig, .051, y, letter, 13, "white", "center", True)
    text(fig, .073, y, title, 16, INK, bold=True)


def source(fig, j, y, role, n):
    x = X + j*DX
    text(fig, x, y, ROLES[role], 14, INK, bold=True)
    text(fig, x+WIDTH, y, n, 10.5, GRAY, "right")


def grid_plot(fig, j, panel):
    x = X+j*DX
    ax = fig.add_axes([x, .594, WIDTH, .157])
    values = np.array([[panel["grid"][d][t]["gain"]["mean"] for t in STEPS] for d in STEPS])
    ax.imshow(values, cmap=GRID, norm=NORM, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(4), STEPS)
    ax.set_yticks(np.arange(4), STEPS if j == 0 else [""]*4)
    ax.set_xticks(np.arange(.5, 3.5, 1), minor=True)
    ax.set_yticks(np.arange(.5, 3.5, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2.6)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, labelsize=12, pad=6, colors=GRAY)
    for (r, c), val in np.ndenumerate(values):
        ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=13.4,
                color="white" if val >= 6.8 else (GRAY if c == 0 else INK),
                weight="normal" if c == 0 else "bold")
    text(fig, x+WIDTH/2, .563, span(panel["change"], signed=True), 11.7, TEAL, "center", True)


def intervals(fig, j, info, y_top):
    x = X+j*DX
    height = .095
    ax = fig.add_axes([x, y_top-height, WIDTH, height])
    ax.set(xlim=(-1., 122.), ylim=(3.5, -.5))
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GRAY, labelsize=10.5, pad=3.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, lw=.85)
    ax.axvline(0, color="#91aaba", lw=1.2)
    for i, (arm, title, color, shape) in enumerate(ROWS):
        rec = info["arms"][arm]["excess" if arm == "stale" else "recovered"]
        value = rec["mean"]
        lo, hi = rec["interval"]
        ax.hlines(i, lo, hi, color=color, lw=2.4)
        ax.vlines([lo, hi], i-.161, i+.161, color=color, lw=1.45)
        ax.plot(value, i, marker=shape, ms=8.9 if shape == "^" else 6.7 if shape == "s" else 7.5,
                color=color, mec="white", mew=1., zorder=5)
        ax.text(hi+3, i, f"{value:.1f}", ha="left", va="center", color=color,
                fontsize=11, weight="bold", bbox=dict(fc="white", ec="none", pad=.4))
        if j == 0:
            text(fig, .045, y_top-height*(i+.5)/4, title, 11.7, color, bold=True)
    text(fig, x+WIDTH/2, y_top-.135, span(info["arms"]["fullmap"]["excess"]),
         11.7, BLUE, "center", True)


def make_figure(data):
    verify(data)
    fig = plt.figure(figsize=(16.5, 14.8), facecolor="white", dpi=130)
    panels = data["panels"]
    text(fig, .039, .960, "Learned memory cues transfer across checkpoints with a refitted gate",
         23.5, INK, bold=True)
    text(fig, .040, .923, "A gate chooses how much to copy. Two inputs describe memory’s uncertainty and how much it disagrees with the decoder.", 13)

    heading(fig, .870, "A", "How much do the cues help after refitting the gate?")
    text(fig, .040, .836, "Within a row, the decoder stays fixed. Each cell shows the drop in log loss versus cue step 0, in millinats per target.", 12.4)
    key = fig.add_axes([.770, .865, .186, .011])
    key.imshow(np.linspace(0,10,256)[None,:], extent=[0,10,0,1], cmap=GRID, norm=NORM, aspect="auto")
    key.set(xticks=[0,2,4,6,8,10], yticks=[])
    key.spines[:].set_visible(False)
    key.tick_params(labelsize=10, length=0, pad=3, colors=GRAY)
    text(fig, .040, .767, "Cue steps   →", 12.4, INK, bold=True)
    text(fig, .040, .687, "Decoder", 12.3, INK, bold=True)
    text(fig, .040, .666, "steps   ↓", 12.3, INK, bold=True)
    text(fig, .040, .635, "0 is a warm", 11.)
    text(fig, .040, .616, "checkpoint", 11.)
    box(fig, .035, .544, .936, .038, PALE)
    text(fig, .041, .571, "Last column", 11.1, INK, bold=True)
    text(fig, .041, .554, "bottom − top", 10.5)
    for j, role in enumerate(ROLES):
        panel = panels[role]
        source(fig, j, .800, role, f"{panel['targets']:,} targets  ·  {panel['groups']} groups")
        grid_plot(fig, j, panel)

    heading(fig, .503, "B", "What does reusing a gate cost, and how much can we recover?")
    text(fig, .040, .470, "Diamonds show how much loss rises when we reuse the gate. Each row below shows how much one change saves relative to reuse.", 12.1)
    for y, name, label in ((.419, "forward", "Forward   0 → 128"), (.232, "backward", "Reverse   128 → 0")):
        text(fig, .040, y+.020, label, 12.7, INK, bold=True)
        box(fig, .035, y-.148, .936, .026, PALE)
        text(fig, .043, y-.135, "Gap after mapping", 11.5, BLUE, bold=True)
        for j, role in enumerate(ROLES):
            source(fig, j, y+.020, role, "millinats per target")
            intervals(fig, j, panels[role]["directions"][name], y)
    text(fig, .040, .057, "The map predicts old gate scores from new inputs without labels. Every forward interval extends above the 1-millinat limit for excess loss.", 11.8, INK)
    text(fig, .040, .028, "Exploratory   ·   Previously examined sources   ·   Three paired seeds   ·   Bars and brackets show 95% intervals from 24,000 group resamples", 11.4, GRAY, bold=True)
    return fig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, nargs="?", default=ROOT/"TRANSPORT.json")
    cli.add_argument("--outdir", type=Path, default=ROOT)
    args = cli.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "text.usetex":False})
    data = json.loads(args.input.read_text(encoding="utf-8"))
    fig = make_figure(data)
    args.outdir.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.outdir/"transport.png", dpi=170)
    fig.savefig(args.outdir/"transport.pdf", metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
