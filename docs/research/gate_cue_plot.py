"""Plot the exploratory descriptor study from aggregate CUE_RESULTS.json."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GRAY, GREEN, RED = "#122f43", "#4f687b", "#00776b", "#a5451f"
RULE, PALE = "#d1e0e9", "#eef5f8"
ROLES = {"diagnostic": "Web", "apnic": "APNIC", "datacite": "DataCite", "pdr": "PDR"}
SWAPS = {"fixed_vote": "A    Keep weights and scale",
         "rescaled_vote": "B    Recenter and rescale",
         "vote": "C    Refit and recalibrate"}
REFITS = {"blank": "Drop both", "peak": "Peak + Σ c²", "base": "Before tilt",
          "stock": "Stock mix", "linear": "Linear entropy", "vote": "Votes"}


def read(p, key):
    r = p["gains"]["raw." + key]
    return r["gain"], *r["interval"]


def check(panels):
    for role in ROLES:
        p = panels[role]
        assert p["counts"]["all"] > p["counts"]["groups"] > 1
        learned = p["levels"]["raw.learned"]["ppl"]
        assert learned > 1
        for key in {*SWAPS, *REFITS}:
            r = p["gains"]["raw." + key]
            v, lo, hi = read(p, key)
            assert len(r["seeds"]) == 3 and np.isfinite([v, lo, hi]).all() and lo <= hi
            z = r["parts"]
            checks = [np.mean(r["seeds"]), z["hit"] + z["miss"], z["event"] + z["conditional"]]
            if "raw." + key in p["levels"]:
                checks.append(1000 * np.log(learned / p["levels"]["raw." + key]["ppl"]))
            np.testing.assert_allclose(checks, v, atol=2e-8, rtol=0)
        contrast = p["within"]["raw.vote-vs-raw.fixed_vote"]
        c, a = [p["gains"]["raw." + k] for k in ("vote", "fixed_vote")]
        np.testing.assert_allclose(np.subtract(c["seeds"], a["seeds"]),
                                   contrast["seeds"], atol=2e-8, rtol=0)
        np.testing.assert_allclose(c["gain"] - a["gain"], contrast["gain"], atol=2e-8, rtol=0)
        assert np.isfinite(contrast["interval"]).all()



def text(fig, x, y, label, size=11, color=GRAY, align="left", bold=False):
    return fig.text(x, y, label, fontsize=size, color=color, ha=align, va="center",
                    weight="bold" if bold else "normal")


def rect(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y), w, h, color=color, lw=0, zorder=-1,
                             transform=fig.transFigure))


def fmt(v, places=2):
    if v == 0:
        return "0.00"
    if abs(v) < .005:
        places = 3
    if abs(v) < .0005:
        return f"{v:+.0e}".replace("-", "−")
    return f"{v:+.{places}f}".replace("-", "−")


def chart(fig, panels, index, key):
    x0 = .159 + index * .278
    ax = fig.add_axes([x0, .568, .204, .208])
    rows = [read(panels[role], key) for role in ROLES]
    left, right = min(0., np.min(rows)), max(0., np.max(rows))
    pad = .08 * (right - left) or .1
    ax.set_xlim(left - pad, right + pad)
    ax.set_ylim(-.48, 3.48)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=6, labelsize=10.5, colors=GRAY)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", lw=.8, color=RULE)
    ax.set_axisbelow(True)
    ax.axvline(0, color=GRAY, lw=1.2)
    text(fig, x0, .81, SWAPS[key], 13.5, INK, bold=True)
    for y, role, (v, lo, hi) in zip(range(3, -1, -1), ROLES, rows):
        color = GREEN if v >= 0 else RED
        ax.plot([lo, hi], [y, y], color=color, lw=2.5, solid_capstyle="round")
        ax.scatter(v, y, s=67, color=color, zorder=4, ec="white", lw=1.1)
        if index == 0:
            ax.text(-.55, y, ROLES[role], transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=12, color=INK, weight="bold")
        ax.text(1.29, y, fmt(v), transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=11.5, color=color, weight="bold")


def comparison(fig, panels):
    # Paired bootstrap of the difference, not a subtraction of interval endpoints.
    rect(fig, .04, .49, .919, .041, "#e6f0f4")
    text(fig, .047, .511, "Extra gain from C over A", 10.6, INK, bold=True)
    for i, (role, label) in enumerate(ROLES.items()):
        row = panels[role]["within"]["raw.vote-vs-raw.fixed_vote"]
        lo, hi = row["interval"]
        value = f'{label}   {fmt(row["gain"], 1)}  [{fmt(lo, 1)}, {fmt(hi, 1)}]'
        text(fig, .311 + .184 * i, .511, value, 10.3, INK, "center")


def table(fig, panels):
    text(fig, .047, .465, "D    Refit the same gate with simpler inputs", 14.5, INK, bold=True)
    text(fig, .954, .465, "A negative gain for “Drop both” means deleting the two cues increases loss.",
         11, align="right")
    x0 = .22
    width = (.959 - x0) / len(REFITS)
    y0, height = .36, .063
    text(fig, .047, .413, "Source", 11.2, INK, bold=True)
    text(fig, .175, .413, "Ref. PPL", 11.2, INK, "center", True)
    for j, title in enumerate(REFITS.values()):
        text(fig, x0 + (j + .5) * width, .413, title, 11.2, INK, "center", True)
    for i, (role, label) in enumerate(ROLES.items()):
        p = panels[role]
        y = y0 - i * height
        rect(fig, .04, y - height / 2, .919, height - .0012, PALE if i % 2 == 0 else "#f8fafb")
        text(fig, .047, y + .011, label, 11.5, INK, bold=True)
        text(fig, .047, y - .011, f'{p["counts"]["all"]:,} tokens', 9.7)
        text(fig, .175, y, f'{p["levels"]["raw.learned"]["ppl"]:.2f}', 11.8, INK, "center")
        for j, key in enumerate(REFITS):
            v, lo, hi = read(p, key)
            xc = x0 + (j + .5) * width
            text(fig, xc, y + .01, fmt(v), 12.5, GREEN if v >= 0 else RED, "center", True)
            text(fig, xc, y - .013, f"[{fmt(lo)}, {fmt(hi)}]", 9.9, GRAY, "center")


def make_plot(data):
    panels = data["panels"]
    check(panels)
    fig = plt.figure(figsize=(15.6, 10.3), dpi=140, facecolor="white")
    text(fig, .046, .944, "Refitting the copy gate recovers most of the loss from swapping cues", 22, INK, bold=True)
    text(fig, .047, .901, "The gate mixes the same decoder and edited votes. A–C substitute vote entropy and total variation from the decoder on remembered words.", 12.4)
    text(fig, .047, .858, "Gain over learned cues   ·   millinats per token", 12.2, INK, bold=True)
    text(fig, .51, .858, "←  Higher loss", 11.4, RED, bold=True)
    text(fig, .65, .858, "Lower loss  →", 11.4, GREEN, bold=True)
    text(fig, .954, .858, "Axes differ in scale", 11, align="right")
    for i, key in enumerate(SWAPS):
        chart(fig, panels, i, key)
    comparison(fig, panels)
    table(fig, panels)
    text(fig, .047, .104, "PPL is perplexity with learned cues. Peak + Σ c² uses the largest vote share and the sum of squared shares. PDR is The Public Domain Review.", 10.9)
    text(fig, .047, .061, "Exploratory   ·   Four previously examined sources   ·   Three seeds averaged together   ·   Paired 95% intervals by web host or publication date", 11, INK, bold=True)
    return fig


if __name__ == "__main__":
    dest = HERE.parent / "demo" if HERE.name == "research" else HERE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=HERE / "CUE_RESULTS.json")
    parser.add_argument("--output", type=Path, default=dest / "gate-cues.png")
    args = parser.parse_args()
    fig = make_plot(json.loads(args.input.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
