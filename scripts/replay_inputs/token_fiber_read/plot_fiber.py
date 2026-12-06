"""Plot held likelihood and the age and direction of observed changes."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS=("distil","neo")
COHORTS=("press","books")
ARMS=("group/ordinary","record/ordinary","group/token","record/representative")
COLORS=("#285f91","#839ab0","#ac693f","#b4a188")
LABELS=("Grouped, ordinary","Record, ordinary","Grouped, token loss","Record, representative loss")


def errorbars(ax, rows, x, color, legend):
    y=np.array([v["gain"] for v in rows])*1000
    ci=np.array([v["ci95"] for v in rows]).T*1000
    ax.errorbar(x,y,yerr=np.abs(ci-y),fmt="o",capsize=3,color=color,label=legend)


def plot(results, fitted, out):
    fig,axs=plt.subplots(2,2,figsize=(12,7.6),layout="constrained")
    primary,compare,dynamics,intervention=axs.ravel()
    samples=[results["summary"][m][s] for m in MODELS for s in COHORTS]
    names=("Distil press","Distil books","Neo press","Neo books")
    ticks=np.arange(len(names))
    for i,(arm,color,label) in enumerate(zip(ARMS,COLORS,LABELS)):
        step=ticks+(i-1.5)*.14
        errorbars(primary,[s["estimated"][arm] for s in samples],step,color,label)
        for j,m in enumerate(MODELS):
            branch=fitted["models"][m]["arms"][arm]
            ages=sorted(map(int,branch["dev"]))
            dynamics.plot(ages,[branch["dev"][str(a)]["gain"]*1000 for a in ages],
                          "o-" if j==0 else "o--",color=color,lw=1.15,ms=3)
    errorbars(compare,[s["direct"]["group_minus_record_ordinary"] for s in samples],ticks,
              COLORS[0],"Grouped minus record")
    compare.axhline(.25,color=".45",ls=":",lw=.9)
    for i,arm in enumerate(ARMS[:2]):
        errorbars(intervention,[s["intervention"][arm]["matched"]["relative_cost_vs_lexical"] for s in samples],
                  ticks+(i-.5)*.18,COLORS[i],LABELS[i])
    primary.legend(frameon=False,ncols=2,fontsize=8,loc="best")
    dynamics.plot([],[],color=".35",label="DistilGPT-2")
    dynamics.plot([],[],"--",color=".35",label="GPT-Neo")
    dynamics.legend(frameon=False,ncols=2,fontsize=8)
    intervention.legend(frameon=False,ncols=2,fontsize=8)
    for ax in axs.ravel():
        ax.axhline(0,color=".63",lw=.75)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color=".91",lw=.6)
    for ax in (primary,compare,intervention):
        ax.set(xticks=ticks,xticklabels=names)
    primary.set(title="Held next-token likelihood",ylabel="Gain vs. lexical (millinats/token)")
    compare.set(title="Does grouping itself help?",ylabel="Paired gain (millinats/token)")
    dynamics.set(title="Development likelihood during learning",xlabel="Adam updates",
                 ylabel="Gain vs. lexical (millinats/token)")
    intervention.set(title="How much extra loss does a matched swap cause?",
                     ylabel="Cost above lexical (millinats/edited token)")
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("fitted")
    p.add_argument("out")
    a=p.parse_args()
    with open(a.results) as r, open(a.fitted) as f:
        plot(json.load(r),json.load(f),a.out)
