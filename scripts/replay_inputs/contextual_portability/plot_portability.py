"""Show checkpoint crossings, candidate availability and fixed-read quality."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(result, cover, output):
    fig, ax=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    sets=(("ecb",("ecb",),"ECB","#285c8c"),("books",("dubois","keller"),"Pooled books","#a96242"))
    tags=("distil_distil","neo_distil","distil_neo","neo_neo","native")
    ticks=("Distil geometry, Distil LM","Neo geometry, Distil LM","Distil geometry, Neo LM",
           "Neo geometry, Neo LM","GPT-Neo refit")
    sequences=("original","more24","more48","diverse12")
    labels=("12","24","48","12 diverse")
    for i,(panel,domains,name,color) in enumerate(sets):
        contrast=[result["contrasts"][k][panel]["full_over_lexical"] for k in tags]
        x=np.array([a["gain"] for a in contrast])*1000
        ci=np.array([a["ci95"] for a in contrast]).T*1000
        ax[0].errorbar(x,np.arange(len(tags))+(i-.5)*.24,xerr=np.abs(ci-x),fmt="o",
                       color=color,capsize=2,label=name)
        rows=[cover["panels"][d]["arms"] for d in domains]
        y=np.asarray([sum(r[k]["ambiguous_available"] for r in rows)
                      /sum(r[k]["targets"] for r in rows)*100 for k in sequences])
        ax[1].bar(np.arange(4)+(i-.5)*.35,y,width=.31,color=color,label=name)
        y=np.asarray([sum(r[k]["targets"]*r[k]["gain"] for r in rows)
                      /sum(r[k]["targets"] for r in rows) for k in sequences])*1000
        ci=np.asarray([cover["intervals"][panel][k] for k in sequences]).T*1000
        ax[2].errorbar(np.arange(4)+(i-.5)*.20,y,yerr=np.abs(ci-y),fmt="o",
                       color=color,capsize=2,label=name)
    ax[0].axvline(0,color=".5",lw=.9)
    ax[0].axvline(.25,color=".5",ls=":",lw=.9)
    ax[0].set(yticks=np.arange(len(tags)),yticklabels=ticks,
              xlabel="Gain vs. lexical (millinats/subword)",title="What transfers between backbones?")
    ax[0].invert_yaxis()
    ax[0].legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2)
    ax[1].set(xticks=np.arange(4),xticklabels=labels,xlabel="Candidate capacity and rule",
              ylabel="Targets with answer among competing records (%)",title="What the history can supply")
    ax[2].set(xticks=np.arange(4),xticklabels=labels,xlabel="Candidate capacity and rule",
              ylabel="Gain vs. 12 slots (millinats/subword)",title="What the fixed read recovers")
    ax[2].axhline(0,color=".5",lw=.9)
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",color=".9",lw=.5,zorder=-1)
    fig.savefig(output,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cross")
    p.add_argument("coverage")
    p.add_argument("output")
    a=p.parse_args()
    with open(a.cross) as x, open(a.coverage) as c:
        plot(json.load(x),json.load(c),a.output)
