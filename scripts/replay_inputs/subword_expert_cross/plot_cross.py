"""Show the observable weighting change and matched training/transfer outcomes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SEEDS=(881431,881449,881461)
DOMAINS=("bronte","wells","thoreau")
COLORS=("#275C91","#25836A","#AC6245")


def plot(root,path):
    audit=json.loads((root/"gradient-audit.json").read_text())
    fitted=[json.loads((root/f"fit-{j}.json").read_text()) for j in SEEDS]
    learning=[json.loads((root/f"learning-{j}.json").read_text()) for j in SEEDS]
    result=json.loads((root/"summary.json").read_text())
    fig,(left,mid,right)=plt.subplots(1,3,figsize=(14,4.4),layout="constrained")
    for base,label,color in (("counts","Counts","#275C91"),("decoder","DistilGPT-2","#AC6245")):
        arm=f"{base}_occurrence"
        train=np.array([[z["train_nll"] for z in f["arms"][arm]] for f in learning])
        dev=np.array([[z["dev"][base] for z in f["fits"][arm]["history"]] for f in fitted])
        tx=np.arange(train.shape[1])
        for table,fmt in ((train,"-"),(dev,"--")):
            delta=(table[:,:1]-table)*1000
            left.plot(tx,delta.mean(axis=0),color=color,linestyle=fmt,label=f"{label}, {'fit' if fmt=='-' else 'dev'}")
            left.fill_between(tx,delta.min(axis=0),delta.max(axis=0),color=color,alpha=.12)
    left.axhline(0,color="0.5",lw=.9)
    left.set(title="Occurrence head during training",xlabel="Training passes",
             ylabel="Gain over fixed cache (millinats/subword)")
    left.legend(frameon=False,fontsize=8,loc="best")

    x=np.arange(3)
    agg=audit["roles"]["dev"]["aggregates"]
    for i,(base,label,color) in enumerate((("counts","Counts","#275C91"),("decoder","DistilGPT-2","#AC6245"))):
        v=np.array(agg[base]["feature_gradient"])*1000
        mid.bar(x+(i-.5)*.35,v,width=.32,color=color,label=label)
    mid.axhline(0,color="0.5",lw=.9)
    mid.set(title="Cache score gradients at one shared read",ylabel="Mean loss derivative × 1,000",
            xticks=x,xticklabels=("Suffix depth","Recency","Clause match"))
    mid.legend(frameon=False,fontsize=8,loc="lower right")

    for i,(name,color) in enumerate(zip(DOMAINS,COLORS)):
        p=result["domains"][name]["decoder"]["all"]["contrasts"]
        for j,(contrast,marker) in enumerate((("decoder_train_occurrence","o"),("decoder_occurrence_over_fixed","s"),
                                             ("decoder_occurrence_over_static","^"))):
            z=p[contrast]
            gain=z["gain"]*1000
            low,high=np.array(z["ci95"])*1000
            right.errorbar(gain,2-j+(i-1)*.18,xerr=[[max(0,gain-low)],[max(0,high-gain)]],marker=marker,
                           color=color,capsize=2.5)
    right.axvline(0,color="0.5",lw=.9)
    right.set(title="Held transfer on the frozen decoder",xlabel="Gain of decoder-trained occurrence\n(millinats/subword)",
              yticks=(0,1,2),yticklabels=("vs matched prototype","vs fixed cache","vs count training"))
    right.legend(handles=[Line2D([0],[0],marker="o",linestyle="none",color=c,label=n.capitalize())
                           for n,c in zip(DOMAINS,COLORS)],
                 frameon=False,fontsize=8,loc="best")
    for ax in (left,mid,right):
        ax.set_axisbelow(True)
        ax.grid(alpha=.16)
    fig.savefig(path,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(a.root,a.output)
