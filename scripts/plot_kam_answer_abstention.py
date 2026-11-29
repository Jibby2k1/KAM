#!/usr/bin/env python3
"""Plot the clean paired generation experiment without using protected text."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARMS=("control","answer_only","answer_and_abstention")
LABELS=("No auxiliary loss","Answer only","Answer + abstention")
METRICS=("answer_em_present","abstain_missing","pair_correct")
TICKS=("Intact EM","Edited rejection","Both correct")


def render(source,destination):
    data=json.loads(source.read_bytes())["results"]
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.facecolor":"#f5f7fa","figure.facecolor":"white"})
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.6),sharey=True,layout="constrained")
    y=np.arange(len(METRICS))
    colors=("#678393","#ad6137","#2b6d5b")
    for i,width in enumerate(("4096","8192")):
        for j,policy in enumerate(("protected","flash")):
            ax=axes[i,j]
            assert data[width][policy]["clean"]["size"]==36
            scores=data[width][policy]["clean"]["metrics"]
            for k,(arm,label,color) in enumerate(zip(ARMS,LABELS,colors,strict=True)):
                levels=[scores[arm][m]["mean"]*100 for m in METRICS]
                ax.barh(y+(k-1)*.23,levels,.21,label=label,color=color)
                for idx,value in enumerate(levels):
                    ax.text(value+1.,y[idx]+(k-1)*.23,f"{value:.1f}",va="center",fontsize=8)
            ax.set(title=f"{policy.capitalize()} · {int(width)//1024}K",xlim=(0,87))
            ax.set_yticks(y,TICKS)
            ax.grid(axis="x",color="#d5dce5",linewidth=.7)
            ax.set_axisbelow(True)
            if i==1:
                ax.set_xlabel("Percent of matched observations")
    axes[0,0].invert_yaxis()
    axes[0,1].legend(loc="lower right",frameon=False)
    fig.suptitle("Grounded generation · 36 clean MuSiQue pairs across three seeds",fontsize=14,fontweight="bold")
    fig.savefig(destination,dpi=175)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    render(a.summary,a.output)
