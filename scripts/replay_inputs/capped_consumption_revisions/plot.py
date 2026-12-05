"""Plot calibration and confidence across the five saved training checkpoints."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS={"gru":"#456c92","signed":"#a2633b","capped":"#00736d"}
NAMES={"gru":"Matched GRU","signed":"Uncapped signed","capped":"Capped signed"}


def plot(d,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":"#fcfbf7",
                         "axes.facecolor":"#fcfbf7","axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(2,2,figsize=(12.75,8.45))
    fig.subplots_adjust(left=.083,right=.972,bottom=.09,top=.79,wspace=.31,hspace=.43)
    fig.text(.065,.96,"Does a cap change what the signed gate learns?",fontsize=22,weight="bold",va="top")
    fig.text(.065,.898,"Real consumer-spending forecast revisions · held source IDs and later quarters",
             fontsize=10.7,va="top")
    a,b,c,e = axes.flat
    panel = d["large"]
    ages = sorted(panel["curves"]["gru"],key=int)
    x = np.arange(len(ages))
    for arm,col in COLORS.items():
        curves = panel["curves"][arm]
        for ax,metric,mult in ((a,"nll",1.),(b,"gap",100.),(c,"wrong_confidence",100.)):
            y = [curves[z][metric] for z in ages]
            ax.plot(x,[np.nan if v is None else v*mult for v in y],"o-",color=col,lw=1.6,
                    ms=4.2,label=NAMES[arm])
        rel = curves[ages[-1]]["bins"]
        xx = [v["confidence"] for v in rel]
        yy = [v["accuracy"] for v in rel]
        e.plot(xx,yy,color=col,lw=1,label=NAMES[arm])
        e.scatter(xx,yy,c=col,s=[10+93*v["mass"] for v in rel],zorder=4)
    for ax,title,ylabel in ((a,"Predictive loss on large revisions","Log loss (nats per pair)"),
                           (b,"Calibration gap on large revisions","Confidence minus accuracy (points)"),
                           (c,"How sure was the model when wrong?","Confidence on errors (%)")):
        ax.set_xticks(x,ages)
        ax.set_xlabel("Saved checkpoint (optimizer update)")
        ax.set_ylabel(ylabel)
        ax.set_title(title,loc="left",fontsize=11,weight="bold",pad=9)
    b.axhline(0,ls=":",lw=.9,color=".47")
    e.plot([.49,1],[.49,1],":",color=".46",lw=.9)
    e.set(xlim=(.49,1),ylim=(.26,1.01),xlabel="Mean forecast confidence",ylabel="Observed accuracy")
    e.set_title("Final reliability on large revisions",loc="left",fontsize=11,weight="bold",pad=9)
    for ax in axes.flat:
        ax.grid(alpha=.21)
    a.legend(loc="best",frameon=False,fontsize=8)
    e.legend(loc="upper left",frameon=False,fontsize=8)
    fig.savefig(out,dpi=175)
    plt.close(fig)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("image",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_bytes()),a.image)
