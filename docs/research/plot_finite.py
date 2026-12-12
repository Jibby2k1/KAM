"""Recreate the paired Fisher-weighting figure from finite gate aggregates.

Place FINITE.json beside the script and run python plot_finite.py.
An alternative input path and --outdir are supported. Only NumPy and
Matplotlib are needed. No resampling from marginal intervals is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GRAY, LINE, PALE = "#122f43", "#4f687b", "#d3e1e9", "#edf4f8"
TEAL, BLUE = "#00776b", "#315ca9"
ROLES = {"diagnostic":"Web", "apnic":"APNIC", "datacite":"DataCite"}
STYLES = {"reference_kl": (TEAL, "o", .176), "nll": (BLUE, "D", -.176)}
X0, WIDTH, DY = .184, .391, .076
XLIM = (-3.25, 6.25)
COL = {"reference_kl":.612, "nll":.799}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-8)


def verify(data):
    """Derive the displayed effects independently from levels and perplexities."""
    check(data["exploratory"] and data["seeds"] == [1101,1102,1103], "unexpected design")
    check(data["rng"] == 731956 and data["draws"] == 24000, "unexpected resampling")
    check(data["decisions"]["geometry"] and not data["decisions"]["prediction"],
          "review the conclusion")
    for direction in ("forward","backward"):
        for role in ROLES:
            panel = data["panels"][direction][role]
            baseline, trial = [panel["arms"][k] for k in ("ols","fisher")]
            scores = panel["fisher_gain_mn"]["ols"]
            for field in STYLES:
                rec = scores[field]
                low, high = rec["interval"]
                check(XLIM[0] < low <= high < XLIM[1] and len(rec["seeds"]) == 3,
                      "unexpected interval or seeds")
                same(rec["mean"], np.mean(rec["seeds"]))
                same(rec["mean"], 1000*(baseline[field]-trial[field]))
            same(scores["nll"]["mean"], 1000*np.log(baseline["ppl"]/trial["ppl"]))
            same(scores["nll"]["seeds"], np.add(scores["hit"]["seeds"],scores["miss"]["seeds"]))
            check(scores["reference_kl"]["interval"][0] > 0 and
                  min(scores["reference_kl"]["seeds"]) > 0, "fidelity conclusion changed")
            low, high = scores["nll"]["interval"]
            if direction == "forward":
                check((high < 0 if role == "diagnostic" else low < 0 < high),
                      "review forward comparison")
            else:
                check(low > 0, "review reverse comparison")
                source = data["panels"]["forward"][role]
                check(all(source[k] == panel[k] for k in ("targets","groups")),
                      "direction totals differ")


def text(fig,x,y,s,size=11.5,color=GRAY,bold=False,align="left"):
    fig.text(x,y,s,ha=align,va="center",fontsize=size,color=color,
             fontweight="bold" if bold else "normal")


def band(fig,y,height):
    fig.add_artist(Rectangle((.034,y-height/2),.933,height,transform=fig.transFigure,
                              facecolor=PALE,edgecolor="none",zorder=-2))


def signed(v):
    return f"{v:+.2f}".replace("-", "−")


def forest(fig, panels, top):
    """Paired forests on one scale. Intervals are marginal paired bootstrap intervals."""
    ax=fig.add_axes([X0,top-3*DY,WIDTH,3*DY])
    ax.set(xlim=XLIM,ylim=(-.5,2.5),xticks=[-3,-2,-1,0,1,2,3,4,5,6],yticks=[])
    ax.tick_params(length=0,labelsize=10.8,colors=GRAY,pad=4)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.axvspan(XLIM[0],0,color="#fff6f0",lw=0,zorder=0)
    ax.grid(axis="x",lw=.85,color=LINE)
    ax.axvline(0,color=INK,linewidth=1.5)
    for i,(role,title) in enumerate(ROLES.items()):
        panel=panels[role]
        y=top-(i+.5)*DY
        text(fig,.045,y+.013,title,13.0,INK,True)
        text(fig,.045,y-.014,f"{panel['targets']:,} targets",10.4)
        for field,(color,marker,offset) in STYLES.items():
            item=panel["fisher_gain_mn"]["ols"][field]
            mean=item["mean"]
            lo,hi=item["interval"]
            pos=2-i+offset
            ax.hlines(pos,lo,hi,color=color,lw=2.3)
            ax.vlines([lo,hi],pos-.09,pos+.09,color=color,lw=1.45)
            ax.plot(mean,pos,marker=marker,color=color,ms=9.8 if marker=="o" else 8.5,
                    mec="white",mew=1.2,zorder=4)
            x=COL[field]
            text(fig,x,y,signed(mean),12.6,color,True)
            text(fig,x+.048,y,f"[{signed(lo)}, {signed(hi)}]",11.1,GRAY)


def legend(fig,field,title):
    color,marker,_=STYLES[field]
    x=COL[field]
    fig.add_artist(Line2D([x+.006],[.801],marker=marker,markersize=9.4,
                         transform=fig.transFigure,color=color))
    text(fig,x+.019,.801,title,12.1,color,True)


def make_figure(data):
    verify(data)
    fig=plt.figure(figsize=(16.4,9.9),facecolor="white")
    text(fig,.038,.944,"A closer match to the reference can raise log loss on real words",22.5,INK,True)
    text(fig,.039,.889,
         "We mapped gate scores between checkpoints with ordinary and Fisher-weighted least squares. Positive values favor Fisher weighting.",13)
    text(fig,.042,.801,"Source",12,INK,True)
    text(fig,X0,.801,"Savings in millinats per target",12,INK,True)
    legend(fig,"reference_kl","Reference KL saved")
    legend(fig,"nll","Word loss saved")
    for top,key,title,summary in (
        (.718,"forward","Forward    0 → 128",
         "Fisher lowers KL on all three sources. Web log loss rises. The other two log-loss intervals include zero."),
        (.379,"backward","Reverse    128 → 0",
         "Both measures improve on all three sources in this retrospective check.")):
        band(fig,top+.027,.049)
        text(fig,.044,top+.027,title,12.7,INK,True)
        text(fig,.238,top+.027,summary,11.9,GRAY)
        forest(fig,data["panels"][key],top)
    text(fig,.041,.084,
         "The reference uses the source gate’s score with the new decoder and memory. We measure KL(reference ‖ candidate) and log loss on observed words.",
         11.2,INK)
    text(fig,.041,.041,
         "Exploratory   ·   Step 0 is a warm checkpoint   ·   Three fixed seeds   ·   Paired 95% intervals from 24,000 host or date resamples",
         11.2,GRAY,True)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",nargs="?",type=Path,default=HERE/"FINITE.json")
    parser.add_argument("--outdir",type=Path,default=HERE)
    args=parser.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.usetex":False})
    fig=make_figure(json.loads(args.input.read_text(encoding="utf-8")))
    args.outdir.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.outdir/"finite.png",dpi=175)
    fig.savefig(args.outdir/"finite.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()
