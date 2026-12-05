"""Show learning trajectories, held effects and what the fitted state uses."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SEEDS=(881431,881449,881461)
TERMS=("term23","term24")
COLORS={"constant":"#526576","conditioned":"#155D99","recurrent":"#A74F2F"}
LABELS={"constant":"Learned constant","conditioned":"Conditioned switch","recurrent":"Matched recurrence"}


def load(root,name):
    return json.loads((root/name).read_text())


def plot(root,out):
    fits=[load(root,f"fit-{seed}.json") for seed in SEEDS]
    held=[load(root,f"held-{seed}.json") for seed in SEEDS]
    summary=load(root,"summary.json")
    fig,(learn,transfer,mechanism)=plt.subplots(1,3,figsize=(14.3,4.25),layout="constrained")
    for arm,color in COLORS.items():
        curves=[]
        for f in fits:
            row=f["fits"][arm]["attempts"][0]
            traces=np.array(row["trace"])
            curves.append((traces[0,0]-traces[:,0])*1000)
        length=max(map(len,curves))
        padded=[np.pad(y,(0,length-len(y)),mode="edge") for y in curves]
        learn.plot(np.mean(padded,axis=0),color=color,label=LABELS[arm])
        learn.fill_between(np.arange(length),np.min(padded,axis=0),np.max(padded,axis=0),color=color,alpha=.14)
    learn.set(title="Learning on textbooks",xlabel="Optimizer iteration",ylabel="Gain from initialization (millinats/byte)")
    learn.legend(frameon=False,fontsize=8,loc="best")

    for j,(name,mark,label) in enumerate((("over_fixed","o","vs frozen Bayes"),
                                           ("over_constant","s","vs learned constant"),
                                           ("over_recurrent","^","vs matched recurrence"),
                                           ("align_features","D","vs rotated covariates"))):
        for i,term in enumerate(TERMS):
            r=summary["terms"][term]["all"]["contrasts"][name]
            mean=1000*r["gain"]
            low,high=np.asarray(r["ci95"])*1000
            t=3-j+(i-.5)*.23
            transfer.errorbar(mean,t,xerr=[[mean-low],[high-mean]],marker=mark,capsize=2.5,
                              color=("#155D99","#12806C")[i],linestyle="none")
    transfer.axvline(0,color="0.4",lw=1)
    transfer.axvline(5,color="0.45",lw=1,linestyle=":")
    transfer.set(title="Conditioned switch on held opinions",xlabel="Gain (millinats/byte)",
                 yticks=range(4),yticklabels=("vs rotated covariates","vs matched recurrence","vs learned constant","vs frozen Bayes"))
    transfer.legend(handles=[Line2D([0],[0],marker="o",color=c,linestyle="none",label=f"Term {t[4:]}")
                             for t,c in zip(TERMS,("#155D99","#12806C"))],fontsize=8,frameon=False,loc="best")

    x=np.arange(2)
    for j,field in enumerate(("rate","destination","trust")):
        values=[np.mean([h["domains"][t]["feature_profiles"][arm][field] for h in held for t in TERMS])
                for arm in ("low_agreement","high_agreement")]
        mechanism.bar(x+(j-1)*.24,values,width=.22,
                      color=("#526576","#155D99","#12806C")[j],
                      label=("Switch rate","Destination trust","Predictive trust")[j])
    mechanism.set(title="What changes when candidates agree",ylabel="Mean probability",
                  xticks=x,xticklabels=("Low agreement","High agreement"))
    mechanism.set_ylim(0,1)
    mechanism.legend(frameon=False,fontsize=8,loc="best")
    for ax in (learn,transfer,mechanism):
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(a.root,a.out)
