"""Plot transfer, ablation gains, and one example of causal trust updating."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(report,one_seed,figure):
    summary=json.loads(report.read_text())
    seed=json.loads(one_seed.read_text())
    domains=("economics","philosophy","writing")
    names=("Economics","Philosophy","Writing")
    colors=("#216F69","#6750A2","#B86E43")
    fig,(accuracy,interventions,trajectory)=plt.subplots(1,3,figsize=(14.2,4.55),
                                                        layout="constrained")
    for row,(domain,name,color) in enumerate(zip(domains,names,colors)):
        result=summary["domains"][domain]["panels"]["all"]["contrasts"]
        for i,key in enumerate(("bayes_over_stateless","bayes_over_recurrent")):
            a=result[key]
            gain=a["gain"];lo,hi=a["ci95"]
            accuracy.errorbar(gain,2*row+i,xerr=[[gain-lo],[hi-gain]],fmt="o",
                              capsize=3,c=color,label=None)
        for i,key in enumerate(("bayes_over_static_prior","bayes_over_no_switch","bayes_far_alignment")):
            a=result[key]
            gain=a["gain"];lo,hi=a["ci95"]
            interventions.errorbar(gain,row+(i-1)*.19,xerr=[[gain-lo],[hi-gain]],fmt=["o","s","^"][i],
                                   capsize=3,c=color,label=(
                                       "Fixed trust","No switching","Far-value sham"
                                   )[i] if row==0 else None)
    accuracy.axvline(.005,color="#868B94",ls=":",label="Advance threshold")
    accuracy.set_yticks(range(6),[f"{name} · {a}" for name in names for a in ("stateless","recurrent")])
    accuracy.set(xlabel="Bayesian gain (nats per byte)",title="Transfer against converged gates")
    accuracy.invert_yaxis()
    accuracy.legend(frameon=False,fontsize=8)
    interventions.set_yticks(range(3),names)
    interventions.invert_yaxis()
    interventions.axvline(0,color="#868B94",lw=.8)
    interventions.set(xlabel="Gain from retaining the component",title="What the rule uses")
    interventions.legend(loc="lower left",frameon=False,fontsize=8)
    trace=seed["domains"]["writing"]["trace"]
    weight=np.array(trace["cache_weight"])
    i=np.arange(len(weight))
    trajectory.plot(i,weight,color="#6750A2",lw=2,label="Updated cache weight")
    trajectory.axhline(trace["static_cache_weight"],color="#227668",ls=":",label="Fixed prior")
    trajectory.set(xlabel="Prediction position",ylabel="Cache weight if available",
                   ylim=(0,.74),title="Trust during a held writing window")
    trajectory.fill_between(i,weight,trace["static_cache_weight"],alpha=.13,color="#6750A2")
    trajectory.legend(frameon=False,fontsize=8)
    for ax in (accuracy,interventions,trajectory):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(figure,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path);p.add_argument("one_seed",type=Path)
    p.add_argument("figure",type=Path);a=p.parse_args()
    plot(a.result,a.one_seed,a.figure)
