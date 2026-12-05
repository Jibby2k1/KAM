"""Compare training loss and calibration in shock and ordinary revision regimes."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"gru":"#456c92","signed":"#a2633b","fixed":"#797768",
          "adaptive":"#806298","hard":"#3d4665","soft":"#66909b","learned":"#00736d"}
NAMES = {"gru":"Matched GRU","signed":"Uncapped signed","fixed":"Fixed cap",
         "adaptive":"Always adaptive","hard":"Hard gate","soft":"Fixed-form soft","learned":"Learned blend"}


def plot(summary,output):
    plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":"#fcfbf7",
                         "axes.facecolor":"#fcfbf7","axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(2,3,figsize=(14,8.6),sharey="col")
    fig.subplots_adjust(left=.077,right=.979,top=.77,bottom=.095,wspace=.28,hspace=.50)
    fig.text(.066,.965,"Does learning the blend improve calibration?",fontsize=22,weight="bold",va="top")
    fig.text(.066,.91,"Real state and local government spending · held forecasters and later target quarters",fontsize=10.7,va="top")
    for i,key in enumerate(("shock","ordinary")):
        a,b,c=axes[i]
        subset=summary[key]
        ages=sorted(subset["curves"]["gru"],key=int)
        x=np.arange(len(ages))
        for arm,color in COLORS.items():
            group=subset["curves"][arm]
            for ax,metric,scale in ((a,"nll",1),(b,"gap",100)):
                ax.plot(x,[group[k][metric]*scale for k in ages],"o-",color=color,lw=1.5,
                        ms=4,label=NAMES[arm],zorder=4 if arm=="learned" else 3)
            end=group[ages[-1]]["bins"]
            pos=[z["confidence"] for z in end]
            obs=[z["accuracy"] for z in end]
            c.plot(pos,obs,lw=1,c=color,alpha=.8)
            c.scatter(pos,obs,s=[10+88*z["mass"] for z in end],c=color,zorder=4)
        title="Shock" if i==0 else "Ordinary"
        fig.text(.077,.815 if i==0 else .426,
                 f"{title} revisions · {subset['rows']:,} pairs in {subset['quarter_count']} quarters · capped blend {subset['routing']['learned']['256']['mean']:.0%}",
                 fontsize=11.2,weight="bold")
        for ax in (a,b):
            ax.set_xticks(x,ages)
            ax.set_xlabel("Saved checkpoint (optimizer update)")
        a.set_ylabel("Log loss (nats per pair)")
        a.axhline(np.log(2),c=".56",ls=":",lw=.8)
        b.set_ylabel("Confidence minus accuracy (points)")
        b.axhline(0,c=".56",ls=":",lw=.8)
        c.plot([.48,1.],[.48,1.],":",color=".45",lw=.75)
        c.set(xlim=(.48,1.01),ylim=(0,1.02),xlabel="Mean forecast confidence",ylabel="Observed accuracy")
        for ax in (a,b,c):
            ax.grid(alpha=.2)
        for ax,title in ((a,"Predictive loss"),(b,"Calibration gap"),(c,"Final reliability")):
            ax.set_title(title,loc="left",fontsize=10.5,weight="bold",pad=8)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper right",bbox_to_anchor=(.983,.881),frameon=False,ncol=7,fontsize=9)
    fig.savefig(output,dpi=170)
    plt.close(fig)


def routing(summary,output):
    fig,(left,right)=plt.subplots(1,2,figsize=(11.9,4.65))
    fig.subplots_adjust(left=.087,right=.968,top=.73,bottom=.18,wspace=.29)
    fig.text(.072,.948,"What the logistic blend learns",fontsize=21,weight="bold",va="top")
    fig.text(.072,.855,"Changes from the initial soft formula and held routing by regime",fontsize=10.5,va="top")
    ages=sorted(summary["coefficients"],key=int)
    x=np.arange(len(ages))
    groups=("shock","ordinary")
    for key,color,label in zip(groups,("#00736d","#456c92"),("Shock","Ordinary"),strict=True):
        detail=summary[key]["routing"]["learned"]
        left.plot(x,[100*detail[a]["mean"] for a in ages],"o-",color=color,label=label)
        values=np.asarray([detail[a]["seed"] for a in ages])*100
        left.fill_between(x,values.min(1),values.max(1),color=color,alpha=.15)
        left.axhline(100*summary[key]["routing"]["soft"]["quarter_weighted_mean"],ls=":",lw=.9,color=color)
    left.set(ylabel="Weight on capped update (%)",ylim=(0,103))
    left.set_title("Held capped weight",loc="left",fontsize=11,weight="bold")
    left.legend(loc="center right",frameon=False,fontsize=8.5)
    coef=np.asarray([summary["coefficients"][a] for a in ages]).reshape(len(ages),-1,4)
    for i,(label,color) in enumerate(zip(("Intercept","Revision size","Past volatility","Disagreement"),
                                        ("#8e8a76","#00736d","#51698e","#a2633b"),strict=True)):
        right.plot(x,coef[:,:,i].mean(1),"o-",color=color,label=label,lw=1.4,ms=4)
        right.fill_between(x,coef[:,:,i].min(1),coef[:,:,i].max(1),color=color,alpha=.10)
    right.axhline(0,color=".45",lw=.65)
    right.set_ylabel("Change in logistic coefficient")
    right.set_title("Effective coefficient changes",loc="left",fontsize=11,weight="bold")
    right.legend(loc="best",frameon=False,fontsize=8.3)
    for ax in (left,right):
        ax.set_xticks(x,ages)
        ax.set_xlabel("Saved checkpoint (optimizer update)")
        ax.grid(alpha=.2)
    fig.savefig(output,dpi=175)
    plt.close(fig)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("image",type=Path)
    p.add_argument("routing_image",type=Path)
    a=p.parse_args()
    summary=json.loads(a.summary.read_bytes())
    plot(summary,a.image)
    routing(summary,a.routing_image)
