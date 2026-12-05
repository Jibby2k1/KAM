"""Compare learning, held scoring and the learned score surface in one figure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from read_model import maps

SEEDS=(881431,881449,881461)


def draw(root,path):
    summary=json.loads((root/"summary.json").read_text())
    fits=[json.loads((root/f"fit-{seed}.json").read_text()) for seed in SEEDS]
    fig,(train,hold,geom)=plt.subplots(1,3,figsize=(13.8,4.3),layout="constrained")
    for arm,label,c in (("separable","Separable","#456C8F"),("interaction","Interactions","#A44C34")):
        traces=[]
        for f in fits:
            line=np.array(f["fits"][arm]["attempts"][0]["trace"])
            traces.append((line[0]-line)*1000)
        span=max(map(len,traces))
        traces=np.array([np.pad(t,(0,span-len(t)),mode="edge") for t in traces])
        x=np.arange(span)
        train.plot(x,traces.mean(axis=0),color=c,label=label)
        train.fill_between(x,traces.min(axis=0),traces.max(axis=0),color=c,alpha=.12)
    train.set(title="Fit on textbook development",xlabel="Optimizer iteration",ylabel="Objective gain (millinats/byte)")
    train.legend(frameon=False,fontsize=8)
    for i,(year,panels) in enumerate(summary["years"].items()):
        c=("#2065A0","#218472")[i]
        for j,(name,mark) in enumerate((("interaction_over_fixed","o"),("interaction_over_separable","s"),
                                          ("separable_over_fixed","^"),("smoothing_gain","D"))):
            z=panels["all"]["contrasts"][name]
            avg=z["gain"]*1000
            lo,hi=np.asarray(z["ci95"])*1000
            hold.errorbar(avg,3-j+(i-.5)*.22,xerr=[[avg-lo],[hi-avg]],marker=mark,color=c,capsize=2.5)
    hold.axvline(0,color="0.4")
    hold.axvline(5,color="0.45",linestyle=":")
    hold.set(title="Held Federal Reserve minutes",xlabel="Gain (millinats/byte)",
             yticks=(0,1,2,3),yticklabels=("Safety smoothing","Separable vs fixed","Interaction vs separable","Interaction vs fixed"))
    hold.legend(handles=[Line2D([0],[0],marker="o",linestyle="none",color=c,label=year)
                        for year,c in zip(summary["years"],("#2065A0","#218472"))],
                loc="upper right",fontsize=8,frameon=False)
    grid=np.linspace(0,1,81)
    plevel,recent=np.meshgrid(grid,grid)
    f=np.stack((plevel,recent,np.full_like(plevel,.5),np.full_like(plevel,.25)),axis=-1)
    observed=[]
    for arm in ("separable","interaction"):
        w=np.mean([v["fits"][arm]["weights"] for v in fits],axis=0)
        observed.append(maps(f,arm)@w)
    delta=observed[1]-observed[0]
    max_abs=np.abs(delta).max()
    img=geom.imshow(delta,origin="lower",extent=(2,6,0,1),aspect="auto",cmap="RdBu_r",vmin=-max_abs,vmax=max_abs)
    geom.set(title="Interaction minus separable score",xlabel="Suffix length (bytes)",ylabel="Recency feature")
    fig.colorbar(img,ax=geom,shrink=.8,label="Logit difference")
    for ax in (train,hold):
        ax.set_axisbelow(True)
        ax.grid(alpha=.15)
    fig.savefig(path,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(a.root,a.out)
