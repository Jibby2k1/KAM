"""Plot checkpoint learning and held-opened paired loss/coverage effects."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SEEDS=(220517,220531,220549)
COLORS={"dot":"#60768c","positive":"#157c75","sham":"#a2643d"}
NAMES={"dot":"NLL-only dot","positive":"Correct address labels","sham":"Age-preserving sham"}


def traces(root):
    out={}
    for arm in NAMES:
        rows=[]
        for seed in SEEDS:
            folder=root/("runs" if arm=="dot" else "auxiliary/runs")
            r=json.loads((folder/f"{seed}-{arm}.json").read_text())
            rows.append(r["ages"] if arm=="dot" else r["stages"])
        out[arm]=rows
    return out


def draw(root,report,out):
    fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout="constrained")
    reports=traces(root)
    for i,(item,title,ylabel) in enumerate((("novel","Recovery on development during training","Share of all targets"),
                                          ("loss","Likelihood during training","Next-token nats"))):
        ax=axes[i,0]
        for arm,ages in reports.items():
            steps=sorted(map(int,ages[0]))
            values=np.asarray([[r[str(t)]["dev"][item] for t in steps] for r in ages])
            ax.plot(steps,values.T,color=COLORS[arm],alpha=.22,linewidth=1)
            ax.plot(steps,values.mean(0),color=COLORS[arm],marker="o",markersize=4,linewidth=2,label=NAMES[arm])
        ax.set(title=title,xlabel="Optimizer step",ylabel=ylabel)
        if i==0:
            ax.legend(frameon=False,loc="upper left",fontsize=9)
    groups=[("test","FineWeb-Edu"),("book","Books"),("fr","Federal Register")]
    for i,(field,title,xlab,scale) in enumerate((
        ("recovery_gain","Quality of hard retrieval on opened text","Gain (percentage points)",100),
        ("nll_gain","Final likelihood on opened text","NLL reduction (nats/token)",1),
    )):
        ax=axes[i,1]
        for j,(role,_) in enumerate(groups):
            panel=report["panels"][role]
            for off,control in ((-.11,"dot"),(.11,"sham")):
                d=panel["contrast"][control][field]
                lo,hi=d["group_seed_ci"]
                ax.hlines(j+off,lo*scale,hi*scale,color=COLORS[control],linewidth=1.5)
                ax.scatter(d["mean"]*scale,j+off,color=COLORS[control],s=28,zorder=3,
                            label=f"Versus {NAMES[control].lower()}" if j==0 else None)
        ax.axvline(0,color="#64748b",linestyle="--",linewidth=1)
        ax.set(title=title,xlabel=xlab,yticks=np.arange(3),yticklabels=[y for _,y in groups],ylim=(2.60,-.62))
        if i==1:
            ax.legend(frameon=False,fontsize=9,loc="lower left")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Learning which earlier tokens deserve an address", fontsize=19,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(a.receipts,json.loads(a.summary.read_text()),a.out)
