"""Display checkpoint trajectories, held comparisons and actual score geometry."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ARMS=("identity","square","silu")
NAMES=("Identity","Signed square","SiLU")
COLORS=("#386991","#8654A5","#B45A36")
SEEDS=(881431,881449,881461)


def render(root,path):
    fit=[json.loads((root/f"fit-{seed}.json").read_text()) for seed in SEEDS]
    held=[json.loads((root/f"held-{seed}.json").read_text()) for seed in SEEDS]
    summary=json.loads((root/"summary.json").read_text())
    fig,(left,center,right)=plt.subplots(1,3,figsize=(13.9,4.4),layout="constrained")
    for a,label,c in zip(ARMS,NAMES,COLORS):
        rows=np.array([[1000*(f["reference_dev_nll"]-v["dev_nll"])
                        for v in f["arms"][a]["history"]] for f in fit])
        left.plot(range(6),rows.mean(axis=0),color=c,label=label,linewidth=1.9)
        left.fill_between(range(6),rows.min(axis=0),rows.max(axis=0),alpha=.14,color=c)
    left.axhline(0,color=".45",lw=.9)
    left.set(title="Learning on opened textbooks",xlabel="Training passes",ylabel="Gain over longer lexical read\n(millinats per byte)")
    left.legend(loc="best",frameon=False,fontsize=8)
    tc=("#21659B","#26816C")
    for j,(name,marker) in enumerate((("exact32_over_fixed","^"),("silu_over_exact32","o"),
                                     ("silu_over_identity","s"),("outer_sham","D"))):
        for i,author in enumerate(("hamilton","madison")):
            z=summary["authors"][author]["all"]["contrasts"][name]
            g=z["gain"]*1000
            low,high=np.asarray(z["ci95"])*1000
            center.errorbar(g,3-j+(i-.5)*.23,xerr=[[g-low],[high-g]],color=tc[i],marker=marker,capsize=2.5)
    center.axvline(0,color=".45",lw=.9)
    center.set(title="Transfer to held essays",xlabel="Gain (millinats per byte)",
               yticks=(0,1,2,3),yticklabels=("True vs shuffled outer","SiLU vs identity","SiLU vs longer lexical","Longer vs six-byte lexical"))
    center.legend(handles=[Line2D([0],[0],marker="o",linestyle="none",color=c,label=a)
                          for a,c in zip(("Hamilton","Madison"),tc)],loc="lower right",fontsize=8,frameon=False)
    arr=np.array([r["authors"][a]["score_geometry"]["cross_arm_score_correlation"]
                  for r in held for a in ("hamilton","madison")]).mean(axis=0)
    im=right.imshow(arr,vmin=.75,vmax=1,cmap="Blues")
    for i in range(3):
        for j in range(3):
            right.text(j,i,f"{arr[i,j]:.3f}",ha="center",va="center",color="white" if arr[i,j]>.91 else "#12283D")
    right.set(title="Held row-centered score correlation",xticks=range(3),yticks=range(3),
              xticklabels=NAMES,yticklabels=NAMES)
    right.tick_params(length=0)
    fig.colorbar(im,ax=right,shrink=.68)
    for ax in (left,center):
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(path,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    render(a.root,a.output)
