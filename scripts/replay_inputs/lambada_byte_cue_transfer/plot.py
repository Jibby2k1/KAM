"""Render only the public aggregate checkpoint curves and cue contrasts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS=("dot","kam_identity","kam_silu","gru")
COLORS=dict(zip(ARMS,("#3d597a","#c17018","#af3052","#168274"),strict=True))
LABELS=dict(zip(ARMS,("Widened dot","Identity KAM","SiLU KAM","GRU"),strict=True))
AGES=("32","128","512","1024")


def draw(result,destination):
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.55),layout="constrained")
    clean,effect,endpoint=axes
    x=range(len(AGES))
    for arm in ARMS:
        data=result["trajectory"][arm]
        for ax,key,scale in ((clean,"clean_accuracy",100),(effect,"cue_margin_drop_over_sham",1)):
            values=[data[age][key] for age in AGES]
            ax.plot(x,[scale*v["mean"] for v in values],marker="o",lw=1.8,ms=3.5,
                    color=COLORS[arm],label=LABELS[arm])
            ax.fill_between(x,*[[scale*v["group_bootstrap_95"][side] for v in values]
                                for side in (0,1)],color=COLORS[arm],alpha=.08,linewidth=0)
    clean.set(title="Predicting the final word",ylabel="Two-candidate accuracy (%)")
    clean.axhline(50.,color="#8495aa",ls=":",lw=1)
    effect.set(title="Effect of the distant cue",ylabel="Sham minus cue margin (nats/word)")
    effect.axhline(0,color="#8495aa",ls=":",lw=1)
    for ax in (clean,effect):
        ax.set_xticks(list(x),AGES)
        ax.set_xlabel("TinyStories training updates")
    for y,arm in enumerate(ARMS):
        values=result["endpoints"][arm]["measures"]
        for key,marker,dy in (("clean_accuracy","o",.13),("local_accuracy","s",-.13)):
            r=values[key]
            low,high=r["group_bootstrap_95"]
            endpoint.errorbar(100*r["mean"],y+dy,
                              xerr=[[100*(r["mean"]-low)],[100*(high-r["mean"])]],
                              color=COLORS[arm],fmt=marker,capsize=2,ms=4,
                              label=({"clean_accuracy":"Whole window","local_accuracy":"Last 16 bytes"}[key]
                                     if y==0 else None))
    endpoint.invert_yaxis()
    endpoint.axvline(50.,color="#8495aa",ls=":",lw=1)
    endpoint.set(title="Does older text help?",xlabel="Final two-candidate accuracy (%)",
                 yticks=range(len(ARMS)),yticklabels=[LABELS[arm] for arm in ARMS])
    clean.legend(frameon=False,ncols=2,fontsize=8,loc="best")
    endpoint.legend(frameon=False,fontsize=8,loc="best")
    for ax in axes:
        ax.title.set(color="#182842",fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.18)
    fig.suptitle("Can small byte models use a distant cue in natural text?",
                 fontsize=20,fontweight="bold",color="#182842")
    fig.savefig(destination,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("aggregate",type=Path)
    p.add_argument("figure",type=Path)
    args=p.parse_args()
    draw(json.loads(args.aggregate.read_text()),args.figure)
