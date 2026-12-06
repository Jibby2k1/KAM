"""Render held finite loss and shortlist movement for fixed-norm credit directions."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"stock":"#165d80", "uniform":"#267356", "random":"#656a72"}
LABELS = {"stock":"Original credit", "uniform":"Equal-share credit", "random":"Random direction"}


def draw(result,path):
    groups=result["results"]["positive"]
    final=groups["8192"]["variants"]
    angles=(.025,.10)
    labels=tuple(map(str,angles))
    fig,ax=plt.subplots(2,2,figsize=(9,6.2),layout="constrained")
    for name,word in LABELS.items():
        reports=[final[name]["radii"][k] for k in labels]
        a=[r["loss"]["full"]["descent_gain"] for r in reports]
        series(ax[0,0],angles,a,1000,COLORS[name],word)
        pred=[r["derivative_prediction"]["mean"]*1000 for r in reports]
        odds=[r["loss"]["full"]["odd"] for r in reports]
        series(ax[0,1],angles,odds,1000,COLORS[name],word)
        ax[0,1].plot(angles,pred,linestyle=":",color=COLORS[name],alpha=.7)
        retention=[r["down_complete_list"] for r in reports]
        changed=[dict(mean=1-z["mean"],source_seed_ci=[1-z["source_seed_ci"][1],1-z["source_seed_ci"][0]])
                 for z in retention]
        series(ax[1,0],angles,changed,100,COLORS[name],word)

    ages=sorted(groups,key=int)
    times=[1024*int(a)/1e6 for a in ages]
    for r,shade in zip(labels,("#cb5626","#6a5590"),strict=True):
        statistics=[groups[a]["uniform_minus_stock"][r]["full"] for a in ages]
        series(ax[1,1],times,statistics,1000,shade,"Radius "+r)
    ax[1,1].legend(frameon=False,fontsize=8)
    handles,tags=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,tags,loc="outside lower center",ncols=3,frameon=False,fontsize=9)
    for p,title,y_label in zip(
        ax.flat,
        ("Loss after the descent step","Observed signed response and derivative",
         "Changes to the hard shortlist","Equal-share gain over original credit"),
        ("NLL saved (millinats/token)","Signed change (millinats/token)",
         "Changed lists (%)","Extra NLL saved (millinats/token)"),strict=True):
        p.set_title(title,fontsize=10.5,fontweight="bold")
        p.set_ylabel(y_label)
        p.axhline(0,color="#a0a2a6",linewidth=.8,zorder=0)
        p.grid(axis="y",alpha=.14)
        p.spines[["top","right"]].set_visible(False)
        if p is not ax[1,1]:
            p.set_xlabel("Parameter update norm")
            p.set_xticks(angles,["0.025","0.10"])
        else:
            p.set_xlabel("Training targets (millions)")
            p.set_xticks(times,["0","2.10","8.39"])
    fig.suptitle("Applying the same-sized credit update to other text",fontweight="bold",fontsize=14)
    fig.savefig(path,dpi=185,facecolor="white")
    plt.close(fig)


def series(axis,x,terms,factor,color,label):
    y=np.array([t["mean"] for t in terms])*factor
    lo,hi=np.asarray([t["source_seed_ci"] for t in terms]).T*factor
    axis.plot(x,y,marker="o",markersize=4,color=color,label=label)
    axis.vlines(x,lo,hi,color=color,alpha=.55)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    draw(json.loads(a.summary.read_text()),a.figure)
