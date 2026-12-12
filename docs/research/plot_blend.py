"""Render the fixed gate-blend study from aggregate BLEND.json.

Use python plot_blend.py or python plot_blend.py INPUT --outdir DIR.
The paired intervals are taken directly from the primary date bootstrap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, GRAY = "#122f43", "#4f687b"
TEAL, BLUE = "#00766a", "#315ca9"
LINE, PALE = "#d5e1e9", "#edf4f8"
ORDER = (
    ("H-L", "Blend vs. learned"),
    ("H-P", "Blend vs. peak"),
    ("H_AB-LL", "L / P   vs.   L / L"),
    ("H_AB-PP", "L / P   vs.   P / P"),
    ("H_BA-LL", "P / L   vs.   L / L"),
    ("H_BA-PP", "P / L   vs.   P / P"),
)
ROW_Y = (.688, .612, .477, .401, .325, .249)
FOREST = (.227, .232)
SPLIT = (.644, .321)
STEP = .076


def check(ok, label):
    if not ok:
        raise ValueError(label)


def same(a, b):
    np.testing.assert_allclose(a, b, atol=2e-8, rtol=0)


def verify(data):
    """Validate the paired estimates, units and evidence behind the labels."""
    p = data["panels"]["date"]
    check((data["family"], data["draws"], data["rng"]) == (6, 24000, 731953),
          "unexpected family or resampling design")
    check(data["seeds"] == [1101, 1102, 1103] and data["decision"]["both"],
          "different seeds or conclusions")
    check(set(p["tests"]) == {k for k, _ in ORDER}, "wrong contrast set")
    check(p["targets"] > p["hits"] > 0 and p["clusters"] >= 48, "target counts")
    for key, _ in ORDER:
        a, b = key.split("-")
        test = p["tests"][key]
        token = test["token"]
        lo, hi = token["adjusted"]
        check(0 < lo <= hi <= 6 and min(token["seeds"]) >= 1 and
              test["pass"] and not test["reverse"], "change the caption or forest scale")
        for part in ("token", "hit", "miss"):
            s = test[part]
            check(np.isfinite([s["mean"], *s["seeds"], *s["adjusted"]]).all() and
                  len(s["seeds"]) == 3, "invalid paired summary")
            same(np.mean(s["seeds"]), s["mean"])
            difference = np.subtract(p["laws"][b][part]["seeds"], p["laws"][a][part]["seeds"])
            same(1000*difference, s["seeds"])
        same(np.add(test["hit"]["seeds"], test["miss"]["seeds"]), token["seeds"])
        same(1000*np.log(p["laws"][b]["ppl"]["geometric"]/p["laws"][a]["ppl"]["geometric"]),
             token["mean"])
        check(all(-1.6 <= test[k]["mean"] <= 6.0 for k in ("hit", "miss")),
              "extend the component axis")
    for k, _ in ORDER[::2]:
        t = p["tests"][k]
        check(t["hit"]["mean"] > 0 > t["miss"]["mean"], "update the learned comparison")
    for k, _ in ORDER[1::2]:
        t = p["tests"][k]
        check(t["miss"]["mean"] > 0 and abs(t["hit"]["mean"]) < .05,
              "update the peak comparison")


def text(fig, x, y, label, size=12, color=GRAY, bold=False, align="left"):
    fig.text(x, y, label, fontsize=size, color=color, va="center", ha=align,
             weight="bold" if bold else "normal")


def rect(fig, x, y, width, height, color, hatch=None):
    fig.add_artist(Rectangle((x, y), width, height, transform=fig.transFigure,
                             facecolor=color, edgecolor="white" if hatch else "none",
                             linewidth=0, hatch=hatch, zorder=-1))


def section(fig, x, letter, title):
    rect(fig, x, .789, .023, .037, INK)
    text(fig, x+.0115, .807, letter, 12.5, "white", True, "center")
    text(fig, x+.032, .807, title, 14.5, INK, True)


def signed(v):
    return f"{v:+.2f}".replace("-", "−")


def axes(fig, area, rows, limits, ticks):
    count = len(rows)
    ax = fig.add_axes([area[0], rows[-1]-STEP/2, area[1], STEP*count])
    ax.set(xlim=limits, ylim=(count-.5, -.5), yticks=[], xticks=ticks)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10.8, colors=GRAY, pad=4,
                   labelbottom=(count==4))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, lw=.85)
    ax.axvline(0, color=GRAY, lw=1.25)
    return ax


def forest(ax, i, token):
    low, high = token["adjusted"]
    ax.hlines(i, low, high, color=INK, lw=2.3)
    ax.vlines([low,high], i-.12, i+.12, color=INK, lw=1.5)
    ax.plot(token["mean"], i, "o", color=INK, ms=10.5,
            markeredgecolor="white", markeredgewidth=1.25, zorder=3)


def split(ax, i, test):
    for key, shift, color in (("hit", -.168, TEAL), ("miss", .168, BLUE)):
        value = test[key]["mean"]
        y = i + shift
        ax.barh(y, value, height=.215, color=color, edgecolor="white", linewidth=0,
                hatch="////" if key == "miss" else None, zorder=2)
        direction = -1 if value < 0 else 1
        ax.text(value + .13*direction, y, signed(value), color=color, fontsize=11.5,
                ha="right" if direction < 0 else "left", va="center", weight="bold",
                bbox=dict(fc="white",ec="none",pad=.2))


def make_figure(data):
    verify(data)
    panel = data["panels"]["date"]
    fig = plt.figure(figsize=(16.4, 9.6), facecolor="white")
    text(fig, .037, .944, "A 50–50 blend beats each gate and both matched pairs", 23, INK, True)
    text(fig, .038, .886,
         f"On {panel['clusters']} held-out Programming Historian articles, averaging the two gates’ copy probabilities reduced log loss in all six tests.",
         13)
    section(fig, .038, "A", "Log loss saved with adjusted intervals")
    text(fig, .038, .756, "Positive values favor the blend. All gains are in millinats per target.", 11.5)
    section(fig, .638, "B", "Where the gain comes from")
    n, hits = panel["targets"], panel["hits"]
    for x, label, color in ((.639, f"In memory  ·  {hits:,}", TEAL),
                            (.812, f"Absent  ·  {n-hits:,}", BLUE)):
        rect(fig, x, .747, .015, .016, color, "////" if color == BLUE else None)
        text(fig, x+.021, .755, label, 11.1, color, True)
    # A single horizontal scale within each panel, including both budgets.
    for a,b in ((0,2),(2,6)):
        ys = ROW_Y[a:b]
        left = axes(fig, FOREST, ys, (-.035,6), np.arange(7))
        right = axes(fig, SPLIT, ys, (-2.70,7.25), [-2,0,2,4,6])
        for i,(key,title) in enumerate(ORDER[a:b]):
            y=ys[i]
            test = panel["tests"][key]
            text(fig, .042, y, title, 12.6, INK, True)
            forest(left,i,test["token"])
            split(right,i,test)
            lo,hi = test["token"]["adjusted"]
            text(fig, .473, y, signed(test["token"]["mean"]), 12.1, INK, True)
            text(fig, .525, y, f"[{lo:.2f}, {hi:.2f}]", 11.4, GRAY)
    rect(fig, .035, .516, .934, .053, PALE)
    text(fig, .043, .542, "Split training", 12, INK, True)
    text(fig, .177, .542,
         "L / P averages the learned gate trained on half A with the peak gate trained on half B. P / L swaps the assignments.", 11.5)
    rect(fig, .035, .027, .934, .12, PALE)
    text(fig,.043,.119,"The blend gains on hits against learned cues and on misses against peak cues. Both contributions use all "
         f"{n:,} targets as the denominator.",11.7,INK,True)
    text(fig,.043,.083,"The first two rows use full training. The last four match gate count and training exposure. A hit means the target word is in memory.",11.5)
    text(fig,.043,.049,"Three paired seeds   ·   24,000 date resamples   ·   Bonferroni intervals for six comparisons at 95% familywise coverage   ·   Components are descriptive",11.1)
    return fig


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", nargs="?", type=Path, default=ROOT/"BLEND.json")
    cli.add_argument("--outdir", type=Path, default=ROOT)
    args=cli.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "text.usetex":False, "hatch.linewidth":.7})
    fig=make_figure(json.loads(args.input.read_text(encoding="utf-8")))
    args.outdir.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.outdir/"blend.png",dpi=175)
    fig.savefig(args.outdir/"blend.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()
