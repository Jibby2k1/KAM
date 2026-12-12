"""Draw local EM contraction factors and finite perturbation checks for four fitted gates.

Run with Python, NumPy and Matplotlib. By default the three SPECTRUM_<seed>.json
records are beside this script. Supply another directory as the positional
argument or set --output for a different plot destination.
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (1101, 1102, 1103)
ARMS = ("free", "lower", "convex", "raw")
TITLES = ("Free", "Floor", "Reweighted mix", "Original votes")
INK, GRAY, RULE = "#122f43", "#4f687b", "#d1e0e9"
COLORS = ("#00776b", "#a5451f", "#315ca9", "#7a5195")
SHAPES = ("o", "s", "D", "^")
X = np.arange(1,15)


def load(directory):
    results = [json.loads((directory/f"SPECTRUM_{s}.json").read_bytes()) for s in SEEDS]
    assert tuple(r["seed"] for r in results) == SEEDS
    def array(name):
        return np.array([[r["arms"][arm][name] for r in results] for arm in ARMS], dtype=float)
    rate = array("eigenvalues")
    assert rate.shape == (4,3,14)
    assert np.diff(rate,axis=2).min() >= -1.e-11
    assert rate.min() >= -1.e-11 and rate.max() < 1.
    assert np.max(abs(rate[0])) == 0
    assert np.max(array("grad_inf")) <= 1.e-10 and np.min(array("min_h")) > 0
    assert np.max(array("reparam_error")) < 2.e-10
    # Check the generalized eigenvalues independently using Cholesky whitening.
    for result in results:
        for arm in ARMS:
            record = result["arms"][arm]
            if "C" in record and "M" in record:
                C, M = np.asarray(record["C"]), np.asarray(record["M"])
                L = np.linalg.cholesky(C)
                matrix = np.linalg.solve(L, np.linalg.solve(L,M).T)
                values = np.linalg.eigvalsh((matrix+matrix.T)/2)
                np.testing.assert_allclose(values,record["eigenvalues"],atol=2.e-10,rtol=0)
                np.testing.assert_allclose(np.linalg.eigvalsh(C-M)[0],record["min_h"],atol=1.e-12)
    # The reported full-mode norm must dominate the absolute diagonal error.
    error = np.zeros_like(rate)
    for suffix in ("", "2"):
        observed, full = array("observed"+suffix), array("errors"+suffix)
        assert observed.shape == full.shape == rate.shape
        assert np.all(abs(rate-observed) <= full+1.e-14) and np.all(full >= 0)
        error = np.maximum(error, full)
    assert error.max() < 1.e-4
    np.testing.assert_allclose(rate[:,:,-1]**10, array("slow10"),atol=1.e-12,rtol=0)
    assert np.all(abs(array("measured10")-array("slow10")) <= array("error10")+1.e-14)
    assert np.max(array("error10")) < 1.e-3
    # Roundoff below zero can occur in a theoretically positive semidefinite pencil.
    return np.maximum(rate,0.), error, float(array("error10").max())


def text(fig, x, y, message, size=11.6, color=GRAY, **kwargs):
    fig.text(x,y,message,fontsize=size,color=color,**kwargs)


def panel(fig, rect, title):
    ax = fig.add_axes(rect)
    ax.set_title(title,loc="left",color=INK,weight="bold",fontsize=14,pad=13)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=RULE,lw=.85)
    ax.tick_params(which="both",length=0,pad=6,labelsize=10.5,colors=GRAY)
    return ax


def lines(ax, x, arr):
    for values, color, shape in zip(arr,COLORS,SHAPES):
        ax.fill_between(x, values.min(0), values.max(0), color=color, alpha=.18, lw=0)
        ax.plot(x,values.mean(0),marker=shape,ms=6.4, mew=.8, mec="white",lw=2.1,color=color)
    ax.set_ylim(-.046,1.052)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))


def percent(v):
    if v == 0:
        return "0%"
    if v < 1.e-4:
        return "<0.01%"
    return f"{v:.2%}" if v < .01 else f"{v:.1%}"


def plot(rate, error, ten_error, output):
    fig = plt.figure(figsize=(15.3,10.4), facecolor="white")
    text(fig,.05,.937,"How much of a small coefficient change survives an EM update?",22,INK,weight="bold")
    text(fig,.05,.89,"Expectation–maximization near a fitted memory gate    /    14 directions per fit    /    Three seeds",13)
    handles = [Line2D([],[],color=c,marker=m,lw=2.1,ms=7.8,mec="white",mew=.8,label=n)
               for c,m,n in zip(COLORS,SHAPES,TITLES)]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.37,.839),ncols=4,
               frameon=False,columnspacing=2.3,handlelength=2.1,fontsize=11.8,labelcolor=INK)
    text(fig,.64,.832,"Lines show the mean. Bands span the seeds.",11.3)
    a = panel(fig,[.088,.525,.413,.232],"A    One step along each local direction")
    b = panel(fig,[.603,.525,.346,.232],"B    Ten steps along the slowest direction")
    c = panel(fig,[.088,.169,.413,.215],"C    Numerical check in all 168 directions")
    d = panel(fig,[.603,.169,.346,.215],"D    Retention at step 10 in the slowest mode")
    lines(a,X,rate)
    a.set(xticks=X,xlim=(.65,14.35))
    a.set_xlabel("Mode rank within each fit, fastest to slowest",color=GRAY,fontsize=11,labelpad=7)
    a.set_ylabel("Perturbation retained",color=GRAY,fontsize=11,labelpad=7)
    slowest = rate[:,:,-1,None] ** np.arange(11)
    lines(b,np.arange(11),slowest)
    b.set(xticks=range(11),xlim=(-.2,10.2))
    b.set_xlabel("Steps of the linearized EM map",color=GRAY,fontsize=11,labelpad=7)
    b.set_ylabel("Perturbation retained",color=GRAY,fontsize=11,labelpad=7)
    fig.add_artist(Line2D([.05,.95],[.454,.454],lw=1,color=RULE))
    # Keep zeros visible. Stagger the four gates and three seeds at each rank.
    floor = 1.e-12
    maximum = max(1.e-10,float(error.max()))
    top_power = int(np.ceil(np.log10(maximum)))
    ticks = list(range(-12,top_power+1))
    if len(ticks)>6:
        ticks = ticks[::2] + ([] if ticks[-1] in ticks[::2] else [ticks[-1]])
    c.set_yscale("log")
    c.set(xticks=X,xlim=(.45,14.55),ylim=(floor/3.8,10.**top_power*2))
    c.set_yticks(10.**np.array(ticks),[r"$\leq 10^{-12}$" if i==-12 and error.min()<floor else rf"$10^{{{i}}}$" for i in ticks])
    for i,(group,color,shape) in enumerate(zip(error,COLORS,SHAPES)):
        for j, values in enumerate(group):
            pos = X+((i-1.5)*3.65+j-1)*.061
            c.scatter(pos,np.maximum(values,floor),s=13.,marker=shape,color=color,lw=0,alpha=.90)
    c.set_xlabel("Mode rank within each fit",color=GRAY,fontsize=11,labelpad=7)
    c.set_ylabel("Response error in C norm",color=GRAY,fontsize=11,labelpad=7)
    d.set_axis_off()
    d.set(xlim=(0,4.5),ylim=(0,4.75))
    for j,seed in enumerate(SEEDS):
        d.text(j+2.,4.42,f"Seed {seed}",ha="center",va="center",fontsize=11.1,color=GRAY)
    end = slowest[:,:,-1]
    for i, (row, color, title) in enumerate(zip(end,COLORS,TITLES)):
        y = 3.52-i
        d.text(0,y,title,ha="left",va="center",fontsize=11.4,color=color,weight="bold")
        for j, value in enumerate(row):
            tone = value/max(1.e-12,float(end.max()))
            d.add_patch(Rectangle((1.52+j,y-.44),.96,.88,facecolor=color,alpha=.06+.27*tone,lw=0))
            d.text(j+2.,y,percent(value),ha="center",va="center",fontsize=12.1,
                   color=INK,weight="bold")
    def scientific(x):
        mantissa, exponent = f"{x:.2e}".split("e")
        return rf"${mantissa} \times 10^{{{int(exponent)}}}$"
    text(fig,.05,.067,"Panel C shows the larger error from perturbations of 10⁻⁵ and 2 × 10⁻⁵. "
         f"Maximum error was {scientific(error.max())} for one step and {scientific(ten_error)} for ten.",11.3,INK)
    text(fig,.05,.026,"Ten-step projections use the slowest factor raised to the tenth power. The gates were fitted by Newton updates. These plots describe local EM only.",11)
    fig.savefig(output,dpi=145)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=HERE)
    destination = HERE.parents[1]/"demo" if HERE.name == "gate_spectrum" and HERE.parent.name == "research" else HERE
    parser.add_argument("--output",type=Path,default=destination/"gate-spectrum.png")
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    plot(*load(args.directory),args.output)
