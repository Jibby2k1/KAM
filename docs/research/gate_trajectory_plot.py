"""Reproduce the cross-checkpoint gate comparison from aggregate JSON.

Run python gate_trajectory_plot.py CUE_TRAJECTORY.json --output trajectory.png.
The input contains only per-source summaries and previously computed paired
intervals. This script never re-estimates intervals from marginal summaries.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GRAY = "#122f43", "#4f687b"
RULE, PALE = "#c9dbe6", "#edf4f8"
TEAL, BLUE, RUST = "#00776b", "#315ca9", "#a5451f"
ROLES = {"diagnostic":"Web", "apnic":"APNIC", "datacite":"DataCite"}
AGES = (0, 8, 32, 128)
ROWS = (("peak_vs_learned",), ("half_vs_learned", "half_vs_peak"))
STYLES = {"peak_vs_learned": (TEAL, "o"), "half_vs_learned": (BLUE, "D"),
          "half_vs_peak": (RUST, "s")}
X = np.arange(4)
X0, WIDTH, SPACE = .186, .233, .265
LIMITS = (-.41,3.41)


def verify(data):
    """Cross-check signs, target denominators, arithmetic mixing and concavity."""
    assert tuple(data["ages"]) == AGES
    for role in ROLES:
        for age in AGES:
            row = data["panels"][role][str(age)]
            c, g, p = row["contrasts"], row["gates"], row["ppl"]
            assert all(np.isfinite(p[k]) and p[k] >= 1 for k in
                       ("native","stock","learned","peak","half"))
            assert all(0 <= g[k] <= 1 for k in ("learned","peak","half"))
            np.testing.assert_allclose(g["half"], (g["peak"]+g["learned"])/2, rtol=0, atol=1e-9)
            for name in (*ROWS[0], *ROWS[1], "learned_vs_stock"):
                rec = c[name]
                a,b = name.split("_vs_")
                actual = 1000 * np.log(p[b] / p[a])
                assert len(rec["seeds"]) == 3
                lo,hi = rec["interval"]
                assert np.isfinite([lo,hi,actual,rec["gain"]]).all() and lo <= hi
                np.testing.assert_allclose([actual,np.mean(rec["seeds"])],rec["gain"],
                                           rtol=0,atol=2.e-7)
            d,u,v = [np.array(c[k]["seeds"]) for k in (*ROWS[0], *ROWS[1])]
            np.testing.assert_allclose(u-v,d,atol=2.e-7,rtol=0)
            assert (u+v >= -2.e-7).all(), "midpoint below average log score"
            if "bonus" in c:
                np.testing.assert_allclose((u+v)/2, c["bonus"]["seeds"],atol=2.e-7,rtol=0)
        for key in (*ROWS[0], *ROWS[1], "learned_vs_stock"):
            if key not in data["changes"][role] and key != "peak_vs_learned":
                continue
            diff = data["changes"][role][key]
            final, warm = [data["panels"][role][str(a)]["contrasts"][key] for a in (128,0)]
            np.testing.assert_allclose(diff["gain"], final["gain"]-warm["gain"], rtol=0, atol=2.e-7)
            np.testing.assert_allclose(diff["seeds"],np.subtract(final["seeds"],warm["seeds"]),
                                       rtol=0, atol=2.e-7)
            lo,hi = diff["interval"]
            assert np.isfinite([lo,hi]).all() and lo <= hi


def text(fig,x,y,label,size=11.5,color=GRAY,align="left",bold=False):
    fig.text(x,y,label,ha=align,va="center",fontsize=size,color=color,
             weight="bold" if bold else "normal")


def rect(fig,x,y,w,h,color):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=color,
                             ec="none",zorder=-1))


def legend(fig,x,y,key,label):
    color, marker = STYLES[key]
    fig.add_artist(Line2D([x-.013,x+.013],[y,y],color=color,linewidth=2,
                          transform=fig.transFigure))
    fig.add_artist(Line2D([x],[y],marker=marker,markersize=8.6,mec="white",mew=.9,
                          color=color,transform=fig.transFigure))
    text(fig,x+.018,y,label,11.8,color,bold=True)


def limits(panels,keys):
    span = [0.]
    for role in ROLES:
        for age in AGES:
            for key in keys:
                c = panels[role][str(age)]["contrasts"][key]
                span.extend([c["gain"],*c["interval"]])
    lo,hi = min(span), max(span)
    pad = .115*(hi-lo) or 1.
    return lo-pad,hi+pad


def xcol(j):
    return X0+j*SPACE


def chart(fig, j, row, records, bounds):
    y0 = (.640,.356)[row]
    ax = fig.add_axes([xcol(j), y0, WIDTH, (.143,.160)[row]])
    ax.set(xlim=LIMITS,ylim=bounds)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,labelsize=11,pad=7,colors=GRAY)
    ax.set_xticks(X,["0 warm","8","32","128"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=(1,2,2.5,5,10)))
    ax.grid(axis="y",lw=.85,color=RULE)
    ax.axhline(0,color=GRAY,linewidth=1.35)
    for index,key in enumerate(ROWS[row]):
        z = [records[str(a)]["contrasts"][key] for a in AGES]
        m = [v["gain"] for v in z]
        lo,hi = np.array([v["interval"] for v in z]).T
        color,marker = STYLES[key]
        x = X + ((index-.5)*.155 if row else 0)
        ax.vlines(x,lo,hi,lw=1.7,color=color)
        ax.hlines(np.r_[lo,hi], np.tile(x-.054,2),np.tile(x+.054,2),lw=1.7,color=color)
        ax.plot(x,m,color=color,lw=2.0,marker=marker,markersize=8.2,mec="white",mew=1.15)
    if row == 0:
        text(fig,xcol(j)+WIDTH/2,.823,list(ROLES.values())[j],14,INK,"center",True)


def signed(x):
    return f"{x:+.2f}".replace("-","−")


def table(fig,panels):
    def rowvals(d):
        p,g,c=d["ppl"],d["gates"],d["contrasts"]
        bonus = (c["half_vs_learned"]["gain"] + c["half_vs_peak"]["gain"])/2
        lead = min(("learned","peak","half"),key=p.get)
        winner = {"learned":"Learned","half":"Half","peak":"Peak"}[lead]
        return (f"{p['native']:.2f}",signed(c["learned_vs_stock"]["gain"]),
                f"{100*g['learned']:.1f}%",f"{100*g['peak']:.1f}%",
                f"{bonus:.2f}",winner)
    labels = ["Decoder perplexity","Learned vs. stock","Learned copy share","Peak copy share",
              "Midpoint bonus","Best point estimate"]
    for i,label in enumerate(labels):
        y = .250-i*.029
        rect(fig,.038,y-.014,.936,.028,PALE if i%2==0 else "#f7fafb")
        text(fig,.044,y,label,11.2,INK,bold=i==5)
    for j,role in enumerate(ROLES):
        if j:
            rect(fig,xcol(j)-.016,.089,.001,.175,"white")
        for k,age in enumerate(AGES):
            x = xcol(j)+WIDTH*(k-LIMITS[0])/(LIMITS[1]-LIMITS[0])
            for i,value in enumerate(rowvals(panels[role][str(age)])):
                color = ({"Learned":INK,"Half":BLUE,"Peak":TEAL}.get(value,INK))
                text(fig,x,.250-i*.029,value,10.9,color,"center",i==5)


def make_plot(data):
    verify(data)
    panels = data["panels"]
    fig = plt.figure(figsize=(17.5,13.3),dpi=145,facecolor="white")
    advances = all(data["changes"][r]["peak_vs_learned"]["interval"][1] < 0 and
                   panels[r]["0"]["contrasts"]["peak_vs_learned"]["gain"] > 0 and
                   panels[r]["128"]["contrasts"]["peak_vs_learned"]["gain"] > 0
                   for r in ROLES)
    title = ("The peak gate’s lead over learned cues shrinks on all three sources"
             if advances else "Which readout works best as the decoder trains?")
    text(fig,.043,.954,title,23,INK,bold=True)
    text(fig,.044,.917,"Two gates are refitted at each checkpoint. Both mix the same decoder and edited votes. The decoder and the learned cues change together.",13)
    text(fig,.044,.860,"A    Peak cues versus learned cues",15.5,INK,bold=True)
    legend(fig,.435,.860,"peak_vs_learned","Peak gain over learned")
    text(fig,.963,.860,"Positive values favor peak cues",12,align="right")
    text(fig,.044,.568,"B    Does the halfway forecast beat both gates?",15.5,INK,bold=True)
    legend(fig,.576,.568,"half_vs_learned","Half over learned")
    legend(fig,.787,.568,"half_vs_peak","Half over peak")
    text(fig,.044,.800,"Change from 0 to 128",11.4,INK,bold=True)
    for j,role in enumerate(ROLES):
        d = data["changes"][role]["peak_vs_learned"]
        lo,hi = d["interval"]
        label = f'{signed(d["gain"])}   [{signed(lo)}, {signed(hi)}]'
        text(fig,xcol(j)+WIDTH/2,.800,label,11.4,TEAL,"center",True)
    text(fig,.044,.727,"Log loss saved",12.2,INK,bold=True)
    text(fig,.044,.706,"millinats per target",11)
    text(fig,.044,.650,"Decoder updates",11.5,INK,bold=True)
    text(fig,.044,.630,"0 is a warm start",11)
    text(fig,.044,.446,"Log loss saved",12.2,INK,bold=True)
    text(fig,.044,.425,"millinats per target",11)
    text(fig,.044,.379,"Half leads when",11.5,INK,bold=True)
    text(fig,.044,.358,"both gains exceed 0",11)
    for row,keys in enumerate(ROWS):
        bounds = limits(panels,keys)
        for j,role in enumerate(ROLES):
            chart(fig,j,row,panels[role],bounds)
    text(fig,.044,.293,"C    What changed at each age?",15.5,INK,bold=True)
    text(fig,.964,.293,"Gains and bonus in millinats per target. The bonus compares Half to the average of the two log scores.",11.5,align="right")
    table(fig,panels)
    text(fig,.044,.063,"Peak uses the largest vote share and the sum of squared shares. Half averages the probability forecasts. Stock is the fixed copier.",11.5)
    text(fig,.044,.031,"Exploratory   ·   Three previously examined sources   ·   Three seeds   ·   Paired 95% intervals by host or date   ·   Ages equally spaced",11.5,INK,bold=True)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",nargs="?",type=Path,default=HERE/"TRAJECTORY.json")
    parser.add_argument("--output",type=Path,default=HERE/"trajectory.png")
    args = parser.parse_args()
    fig = make_plot(json.loads(args.input.read_text()))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.output)
    plt.close(fig)
