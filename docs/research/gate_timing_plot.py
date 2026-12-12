"""Plot archived geometry and paired age-128 timing effects.

Run python gate_timing_plot.py next to GATE_TIMING_RESULTS.json, or supply
an input JSON and optional --out file. Requires NumPy and Matplotlib only.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
INK, MUTED, RULE = "#142B43", "#405970", "#D3E0EA"
BLUE, TEAL, RUST = "#2A5DA3", "#00766C", "#A74016"
METHODS = (("batch", "Batch Adam"), ("token", "Token Fisher"))


def plot(path, output):
    data = json.loads(path.read_text())
    budgets = data["movement"]["targets"]
    signed = data["contrasts"]["128"]
    levels = data["levels"]["128"]
    assert data["seeds"] == [1101, 1102, 1103] and data["exploratory"]
    assert data["counts"]["all"] == 53999 and data["bootstrap"]["hosts"] == 64
    assert data["movement"]["matched_steps"] == 1536 and data["movement"]["worst"] <= 1e-5
    for name in ("uniform", "reverse"):
        np.testing.assert_allclose(budgets[name]["sums"], budgets["selected"]["sums"], rtol=1e-12)
        for arm, _ in METHODS:
            c = signed["selected_over_"+name+"_"+arm]
            diffs = 1000*np.subtract(levels[name+"_"+arm]["seeds"],levels["selected_"+arm]["seeds"])
            np.testing.assert_allclose(diffs,c["seeds"],atol=1e-10,rtol=0)
            assert abs(np.mean(diffs)-c["gain"])<1e-10
            if name=="reverse":
                assert min(diffs)>0
    np.testing.assert_allclose(budgets["selected"]["mean_targets"][::-1],budgets["reverse"]["mean_targets"])
    plt.rcParams.update({
        "font.family":"DejaVu Sans", "font.size":13, "text.color":INK, "axes.labelcolor":INK,
        "axes.spines.top":False, "axes.spines.right":False, "axes.linewidth":1.15,
        "xtick.color":MUTED, "ytick.color":MUTED, "axes.edgecolor":RULE, "axes.titlepad":10,
        "axes.titleweight":"bold","axes.titlesize":15.5,"figure.facecolor":"white",
        "savefig.facecolor":"white","svg.fonttype":"none",
    })
    fig = plt.figure(figsize=(13.8,7.75))
    fig.text(.028,.919,"Reversing the KL schedule raised loss in every seed",weight="bold",fontsize=23.6)
    fig.text(.029,.85,"Original uses Adam’s measured KL. Each schedule keeps the total and batch order fixed per seed.",color=MUTED,fontsize=15.5)
    ax = fig.add_axes([.081,.264,.373,.464])
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=RULE,linewidth=1)
    ax.set(xlim=(-1,129),ylim=(-.015,1.015),xticks=[0,32,64,96,128],yticks=np.arange(5)/4)
    ax.tick_params(length=0,pad=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_title("Cumulative share of KL spent",loc="left")
    ax.set_xlabel("Training step",labelpad=10)
    for name,color,ls in (("selected",BLUE,"-"),("uniform",TEAL,(0,(5,3))),("reverse",RUST,"-")):
        k=np.asarray(budgets[name]["mean_targets"])
        assert len(k)==128 and np.all(k>0)
        y=np.r_[0,np.cumsum(k)]/np.sum(k)
        assert abs(y[8]-budgets[name]["through8"]) < 1e-12
        ax.plot(np.arange(129),y,color=color,linewidth=3.2,ls=ls,zorder=3)
        if name=="selected":
            ax.plot(8,y[8],"o",ms=9.5,mec="white",mew=1.4,color=color,zorder=4)
            ax.annotate(f"{y[8]:.1%} by step 8",xy=(8,y[8]),xytext=(11,.472),
                        color=color,fontsize=12.7,weight="bold",
                        arrowprops={"arrowstyle":"-","lw":1.3,"color":color,"shrinkA":4,"shrinkB":6})
    ax.text(10,.849,"Original",color=BLUE,weight="bold",fontsize=14)
    ax.text(78,.461,"Uniform",color=TEAL,weight="bold",fontsize=14,rotation=34,ha="center",
            rotation_mode="anchor")
    ax.text(69,.087,"Reversed",color=RUST,weight="bold",fontsize=14)
    fig.text(.543,.753,"Extra loss vs. original at step 128",weight="bold",fontsize=15.5)
    fig.text(.543,.707,"Millinats per token   ·   Different horizontal scales",color=MUTED,fontsize=12.5)
    for j,(plan,color,title,limits,ticks) in enumerate([
            ("uniform",TEAL,"Uniform",(-.35,1.75),[0,.5,1,1.5]),
            ("reverse",RUST,"Reversed",(-2,50),[0,10,20,30,40,50])]):
        y0=.50-.256*j
        panel=fig.add_axes([.655,y0,.251,.138])
        panel.set(xlim=limits,ylim=(-.48,1.47),xticks=ticks,yticks=[1,0])
        panel.set_yticklabels([name for _,name in METHODS],fontsize=12.8)
        panel.spines["left"].set_visible(False)
        panel.grid(axis="x",color=RULE,lw=1.05)
        panel.axvline(0,color=MUTED,lw=1.25)
        panel.tick_params(length=0,pad=6,labelsize=12.5)
        fig.text(.543,y0+.152,title,color=color,fontsize=14.2,weight="bold")
        fig.text(.972,y0+.152,"Mean",ha="right",color=MUTED,fontsize=12.2)
        for i,(arm,_) in enumerate(METHODS):
            val=signed[f"selected_over_{plan}_{arm}"]
            lo,hi=val["interval"]
            center=1-i
            # The three circles are vertically offset in seed order to show close values.
            panel.hlines(center-.13,lo,hi,color=color,linewidth=3.4,zorder=3)
            panel.vlines([lo,hi],center-.23,center-.03,color=color,linewidth=1.7,zorder=3)
            panel.scatter([val["gain"]],[center-.13],marker="D",color=color,s=24 if i==1 and j==1 else 58,linewidth=.75,
                          edgecolor="white",zorder=5)
            panel.scatter(val["seeds"],center+np.array([.34,.18,.02]),s=41,
                          facecolor="white",edgecolor=INK,lw=1.4,zorder=4)
            panel.text(1.266,center,f'{val["gain"]:+.2f}',transform=panel.get_yaxis_transform(),
                       ha="right",va="center",fontsize=13.4,weight="bold",color=color)
    fig.add_artist(plt.Line2D([.03,.97],[.145,.145],transform=fig.transFigure,color=RULE,lw=1.1))
    fig.text(.029,.091,"Open circles show the three fits. Diamonds show means with paired 95% host intervals, conditional on those fits.",
             fontsize=12.3,color=INK)
    fig.text(.029,.038,"Exploratory replay with a frozen decoder   ·   53,999 diagnostic tokens   ·   64 hosts   ·   4,000 paired resamples",
             fontsize=12.4,color=MUTED)
    fig.savefig(output,dpi=175,metadata={"Creator":"KAM"})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",nargs="?",type=Path,default=HERE/"GATE_TIMING_RESULTS.json")
    parser.add_argument("--out",type=Path,default=(HERE.parent/"demo" if HERE.name=="research" else HERE)/"gate-timing.png")
    args=parser.parse_args()
    plot(args.input,args.out)
