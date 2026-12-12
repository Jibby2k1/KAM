"""Render the retrospective gate mismatch figure from aggregate data.

Requires NumPy and Matplotlib. Run
    python gate_mismatch_plot.py CUE_TRAJECTORY.json --output mismatch.png
All paths are relative to the working directory unless absolute.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

INK, GRAY = "#122f43", "#4f687b"
RULE, PALE = "#c9dbe6", "#edf4f8"
ROLES = {"diagnostic": ("Web", "#315ca9", "o"),
         "apnic": ("APNIC", "#00776b", "s"),
         "datacite": ("DataCite", "#a5451f", "D")}
AGES = (0, 8, 32, 128)
CUES = ("learned", "peak")


def contrast(cell, cue):
    return cell["contrasts"][f"{cue}_vs_late_{cue}"]


def verify(data):
    """Check the loss direction, subgroup sums, paired average and final identity."""
    assert tuple(data["ages"]) == AGES
    for role in ROLES:
        cells = data["panels"][role]
        assert len({(v["targets"], v["groups"]) for v in cells.values()}) == 1
        for age in AGES:
            row = cells[str(age)]
            for cue in CUES:
                c = contrast(row, cue)
                val, (lo, hi) = c["gain"], c["interval"]
                assert len(c["seeds"]) == 3 and np.isfinite([val, lo, hi]).all()
                assert lo <= hi
                shift = 1000 * np.log(row["ppl"]["late_" + cue] / row["ppl"][cue])
                np.testing.assert_allclose(
                    [shift, np.mean(c["seeds"]), c["parts"]["hit"] + c["parts"]["miss"]],
                    val, atol=1.e-8, rtol=0.)
                if age == AGES[-1]:
                    assert [val, lo, hi, *c["seeds"]] == [0.] * 6
                    assert row["gates"][cue] == row["gates"]["late_" + cue]
        # The headline describes these observed warm-start point estimates.
        assert contrast(cells["0"], "learned")["gain"] > abs(contrast(cells["0"], "peak")["gain"])


def label(fig, x, y, s, size=11.8, color=GRAY, ha="left", bold=False):
    fig.text(x, y, s, fontsize=size, color=color, va="center", ha=ha,
             weight="bold" if bold else "normal")


def patch(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x,y), w,h, transform=fig.transFigure, ec="none",
                             fc=color, zorder=-1))


def legend(fig, x, role):
    name, color, marker = ROLES[role]
    fig.add_artist(Line2D([x-.013, x+.013], [.805,.805], transform=fig.transFigure,
                          color=color, lw=2))
    fig.add_artist(Line2D([x], [.805], transform=fig.transFigure, marker=marker,
                          markeredgecolor="white", markeredgewidth=.8,
                          markersize=9, color=color))
    label(fig, x+.020, .805, name, 12.5, color, bold=True)


def axes(fig, panels, cue, x0):
    ax = fig.add_axes([x0, .431, .385, .287])
    # Align zero across panels. A unit of height spans 100 times as much in A.
    factor = 1 if cue == "learned" else .01
    low, high = -25*factor, 115*factor
    ax.set(xlim=(-.39,3.39), ylim=(low,high))
    ax.set_yticks(np.arange(-20,101,20)*factor)
    ax.set_xticks(np.arange(4), ["0 warm", "8", "32", "128"])
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=RULE, lw=.85)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, colors=GRAY, labelsize=11.3, pad=7)
    ax.axhline(0, color=GRAY, lw=1.35)
    for i, (role, (_, color, marker)) in enumerate(ROLES.items()):
        records = [contrast(panels[role][str(a)], cue) for a in AGES]
        v = np.array([c["gain"] for c in records])
        lo, hi = np.array([c["interval"] for c in records]).T
        assert low < min(lo.min(),v.min()) and max(hi.max(),v.max()) < high
        x = np.arange(4) + (i-1)*.118
        ax.vlines(x, lo, hi, lw=1.85, color=color)
        ax.hlines(np.r_[lo,hi], np.tile(x-.043,2), np.tile(x+.043,2),lw=1.75,color=color)
        ax.plot(x,v,lw=2.2,color=color)
        ax.plot(x,v,ls="none",color=color,marker=marker,ms=8.9,mec="white",mew=1.15,zorder=5)
    name = "A    Learned cues" if cue == "learned" else "B    Peak cues"
    label(fig, x0,.753,name,15,INK,bold=True)
    if cue == "peak":
        label(fig,x0+.385,.753,"100× vertical magnification",12,"#a5451f","right",True)


def value(x):
    return f"{x:+.3f}".replace("-", "−")


def table(fig, panels):
    label(fig,.045,.343,"Warm start   ·   decoder step 8,704",14.5,INK,bold=True)
    label(fig,.955,.343,"At 128 additional updates both procedures use the same gate, so the cost is exactly zero.",
          11.5,ha="right")
    label(fig,.053,.294,"Source",11.8,INK,bold=True)
    label(fig,.236,.294,"Targets",11.8,INK,"right",True)
    for x, name in ((.429,"Learned"),(.778,"Peak")):
        label(fig,x,.294,name+" cost   [95% interval]",11.8,INK,"center",True)
    for i,(role,(name,color,marker)) in enumerate(ROLES.items()):
        y = .250-i*.043
        row = panels[role]["0"]
        patch(fig, .042, y-.020, .916, .041, PALE if i!=1 else "#f8fafb")
        label(fig,.053,y,name,12.1,color,bold=True)
        label(fig,.236,y,f'{row["targets"]:,}',12.1,INK,"right")
        for x,cue in zip((.429,.778),CUES):
            z = contrast(row,cue)
            lo,hi = z["interval"]
            label(fig,x,y,f'{value(z["gain"])}    [{value(lo)}, {value(hi)}]',
                  12.5,INK,"center",True)


def draw(data):
    verify(data)
    panels = data["panels"]
    fig = plt.figure(figsize=(16.5,10.8), dpi=145, facecolor="white")
    label(fig,.044,.949,"Reusing the final gate on early inputs costs more with learned cues",
          21,INK,bold=True)
    label(fig,.045,.898,"Compare a fresh fit at each checkpoint with the gate fitted after 128 updates, including its coefficients, training means, scales and calibration.",12.6)
    label(fig,.045,.857,"Cost = final gate loss − fresh fit loss",13.1,INK,bold=True)
    label(fig,.956,.857,"Millinats per target   ·   Positive values favor refitting",12.6,INK,"right",True)
    for x, role in zip((.063,.170,.294),ROLES):
        legend(fig,x,role)
    label(fig,.956,.805,"Additional decoder updates   ·   Equal spacing   ·   Different vertical scales",11.6,ha="right")
    axes(fig,panels,"learned",.094)
    axes(fig,panels,"peak",.567)
    table(fig,panels)
    label(fig,.045,.108,"Each checkpoint supplies its own native decoder and the six coefficients used to compute learned cues. Peak uses the largest vote share and the sum of squared shares.",10.9)
    label(fig,.045,.071,"Retrospective only   ·   The final gate looks ahead. Changes across checkpoints do not establish a training benefit.",11.5,INK,bold=True)
    label(fig,.045,.037,"Three previously examined sources   ·   Three seeds carried together in paired 95% intervals by web host or publication date",10.9)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("TRAJECTORY.json"))
    parser.add_argument("--output", type=Path, default=Path("mismatch.png"))
    args = parser.parse_args()
    fig = draw(json.loads(args.input.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
