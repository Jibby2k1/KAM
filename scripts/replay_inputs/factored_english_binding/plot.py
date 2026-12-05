"""Plot the structured learner, its decision plane, and its order failure."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


COLORS = {"endpoint":"#237c91","span":"#bd603a"}
NAMES = {"endpoint":"Endpoint labels","span":"Assignment-span labels"}


def plot(outcome,destination):
    fig,axes=plt.subplots(1,3,figsize=(14,6),gridspec_kw={"width_ratios":[1.,1.1,1.08]})
    fig.subplots_adjust(left=.065,right=.98,top=.74,bottom=.235,wspace=.37)
    panel=outcome["results"]["hotpot-unseen-train"]
    ages=outcome["ages"][1:]
    offsets=np.log2(ages)
    first,geometry,ordering=axes
    for arm,color in COLORS.items():
        rows=[row for name,row in panel["metrics"].items() if name.endswith(":"+arm)]
        traces=np.asarray([[100*row[str(age)]["full"]["strict"] for age in ages] for row in rows])
        first.fill_between(offsets,traces.min(0),traces.max(0),color=color,alpha=.17)
        first.plot(offsets,traces.mean(0),color=color,marker="o",ms=4,lw=2)
    first.set_title("Learning the article assignment",loc="left",fontsize=12.5,weight="bold")
    first.set_xlabel("Training updates, log scale")
    first.set_ylabel("All-eight held accuracy (%)")
    first.set_xticks([0,2,4,6,7],["1","4","16","64","128"])
    first.set_ylim(-2,104)
    first.grid(axis="y",alpha=.25)

    rules=np.asarray(outcome["rule"]["cue_scores"])
    rows=[row for name,row in panel["metrics"].items() if name.endswith(":span")]
    points={}
    for step in ("0","128"):
        q=np.asarray([row[step]["mean_scores_by_view"] for row in rows])
        points[step]=q[:,:,0]/rules[0]
    largest=max(1.0,1.24*np.abs(points["128"]).max())
    geometry.axvline(0,color="#76869b",alpha=.65,lw=1)
    geometry.axhline(0,color="#76869b",alpha=.65,lw=1)
    for x,y in ((0,0),(-largest,-1.15)):
        geometry.add_patch(plt.Rectangle((x,y),largest,1.15,color="#207d83",alpha=.12,linewidth=0))
    for x,y in ((-largest,0),(0,-1.15)):
        geometry.add_patch(plt.Rectangle((x,y),largest,1.15,color="#b95237",alpha=.12,linewidth=0))
    signs=np.asarray([1,-1,-1,1])
    for current_rule in rules:
        for target in (-1,1):
            columns=signs==target
            start=points["0"][:,columns].mean()
            end=points["128"][:,columns].mean()
            color="#1b7583" if target*current_rule>0 else "#ad5239"
            geometry.scatter(start,current_rule,s=52,facecolor="white",edgecolor=color,lw=1.3,zorder=3)
            geometry.annotate("",xy=(end,current_rule),xytext=(start,current_rule),
                              arrowprops={"arrowstyle":"->","lw":1.6,"color":color,"alpha":.9})
            geometry.scatter(end,current_rule,c=color,s=62,edgecolor="white",linewidth=1,zorder=4)
    geometry.set_title("Two learned scores form a product",loc="left",fontsize=12.5,weight="bold")
    geometry.set_xlabel("Article score, aligned to the first target")
    geometry.set_ylabel("Choice-rule score")
    geometry.set_xlim(-largest,largest)
    geometry.set_ylim(-1.15,1.15)
    geometry.set_yticks([rules[1],0,rules[0]],["Switch","0","Keep"])
    geometry.text(0,.08,"Axes are ties",fontsize=8.5,ha="center",color="#425971",
                  bbox={"facecolor":"white","edgecolor":"none","alpha":.8,"pad":3})

    for i,(arm,color) in enumerate(COLORS.items()):
        original=[r["128"] for k,r in panel["metrics"].items() if k.endswith(":"+arm)]
        by_control=[original]+[
           [r for k,r in panel["ordering_controls"][name]["final_metrics"].items() if k.endswith(":"+arm)]
           for name in ("order_matched","order_crossed")]
        values=[100*np.mean([row["full"]["strict"] for row in entries]) for entries in by_control]
        bars=ordering.bar(np.arange(3)+(i-.5)*.34, values, width=.32,color=color)
        for bar,value in zip(bars,values,strict=True):
            ordering.text(bar.get_x()+bar.get_width()/2,max(value,1)+2,f"{value:.0f}%",
                          ha="center",fontsize=8.5,color="#263648")
    ordering.set_xticks([0,1,2],["Original\nnotes","First role\nfirst","Second role\nfirst"])
    ordering.set_ylim(0,110)
    ordering.set_title("Reverse the order of role statements",loc="left",fontsize=12.5,weight="bold")
    ordering.set_ylabel("All-eight held accuracy (%)")
    ordering.grid(axis="y",alpha=.25)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)

    fig.text(.065,.94,"The reader can bind the cues when the note follows its correspondence rule",
             va="top",fontsize=20,weight="bold",color="#142539")
    fig.text(.065,.85,"512 held article pairs, eight matched fits. The rewritten notes keep the same correct assignments.",
             fontsize=11,va="top",color="#425971")
    legend=[Line2D([],[],color=color,marker="o",label=NAMES[arm]) for arm,color in COLORS.items()]
    fig.legend(handles=legend,loc="lower left",bbox_to_anchor=(.061,.075),frameon=False,ncol=2,fontsize=9)
    fig.text(.43,.117,"The open marker is update 0. The solid marker is update 128.",color="#425971",fontsize=9)
    fig.text(.43,.082,"The product is positive in teal regions.",color="#425971",fontsize=9)
    for extension in ("png","pdf"):
        fig.savefig(destination.with_suffix("."+extension),dpi=150,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    plot(json.loads(args.result.read_bytes()),args.destination)
