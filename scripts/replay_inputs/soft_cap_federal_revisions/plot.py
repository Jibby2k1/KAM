"""Compare training loss and calibration in shock and ordinary revision regimes."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"gru":"#456c92","signed":"#a2633b","fixed":"#797768",
          "adaptive":"#806298","hard":"#3d4665","soft":"#00736d"}
NAMES = {"gru":"Matched GRU","signed":"Uncapped signed","fixed":"Fixed cap",
         "adaptive":"Always adaptive","hard":"Hard gate","soft":"Soft gate"}


def plot(summary,output):
    plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":"#fcfbf7",
                         "axes.facecolor":"#fcfbf7","axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(2,3,figsize=(14,8.6),sharey="col")
    fig.subplots_adjust(left=.077,right=.979,top=.77,bottom=.095,wspace=.28,hspace=.50)
    fig.text(.066,.965,"Does blending the cap improve forecast calibration?",fontsize=22,weight="bold",va="top")
    fig.text(.066,.91,"Real federal government spending · held forecasters and later target quarters",fontsize=10.7,va="top")
    for i,key in enumerate(("shock","ordinary")):
        a,b,c=axes[i]
        subset=summary[key]
        ages=sorted(subset["curves"]["gru"],key=int)
        x=np.arange(len(ages))
        for arm,color in COLORS.items():
            group=subset["curves"][arm]
            for ax,metric,scale in ((a,"nll",1),(b,"gap",100)):
                ax.plot(x,[group[k][metric]*scale for k in ages],"o-",color=color,lw=1.5,
                        ms=4,label=NAMES[arm],zorder=4 if arm=="soft" else 3)
            end=group[ages[-1]]["bins"]
            pos=[z["confidence"] for z in end]
            obs=[z["accuracy"] for z in end]
            c.plot(pos,obs,lw=1,c=color,alpha=.8)
            c.scatter(pos,obs,s=[10+88*z["mass"] for z in end],c=color,zorder=4)
        title="Shock" if i==0 else "Ordinary"
        fig.text(.077,.815 if i==0 else .426,
                 f"{title} revisions · {subset['rows']:,} pairs in {subset['quarter_count']} quarters · capped blend {subset['routing']['soft']['quarter_weighted_mean']:.0%}",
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
    fig.legend(handles,labels,loc="upper right",bbox_to_anchor=(.983,.881),frameon=False,ncol=6,fontsize=9)
    fig.savefig(output,dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("image",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_bytes()),a.image)
