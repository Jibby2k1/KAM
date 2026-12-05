"""Render learning, the learned assignment-score plane, and frozen edits."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

AGES=(0,1,4,16,32,64,128)
GRAY="#68768a"
TEAL="#157a85"
RUST="#ad533b"
INK="#142539"


def plot(result, output):
    role=result["roles"]["hotpot-unseen-train"]
    groups={name:[row for key,row in role["flow"].items() if key.endswith(":"+name)]
            for name in ("monotone","flexible")}
    fig,axes=plt.subplots(1,3,figsize=(14,6),gridspec_kw={"width_ratios":[1,1,1.05]})
    fig.subplots_adjust(left=.066,right=.98,top=.72,bottom=.24,wspace=.4)
    left,center,right=axes

    for name,color,label in (("monotone",GRAY,"One mapping"),("flexible",TEAL,"Two mappings")):
        samples=np.array([[100*row[str(step)]["both_orders"][0] for step in AGES] for row in groups[name]])
        left.fill_between(range(len(AGES)),samples.min(0),samples.max(0),alpha=.15,color=color)
        left.plot(samples.mean(0),marker="o",lw=2.1,ms=4,color=color,label=label)
    left.set_xticks(range(len(AGES)),AGES)
    left.set_xlabel("Training updates")
    left.set_ylabel("Perfect across both orders (%)")
    left.set_title("Learning the correspondence",loc="left",weight="bold",fontsize=12)
    left.legend(frameon=False,loc="center right",fontsize=9)

    scale=np.array([-1.,8.1])
    center.fill_between(scale,scale,8.1,color=RUST,alpha=.10)
    center.fill_between(scale,-1.,scale,color=TEAL,alpha=.11)
    center.plot(scale,scale,color=GRAY,lw=.9,ls="--")
    center.set(xlim=(-1.,8.1),ylim=(-1.,8.1),
               xlabel="Score for same-order mapping",ylabel="Score for crossed mapping")
    center.set_aspect("equal")
    center.set_title("Where the two scores move",loc="left",weight="bold",fontsize=12)
    for orientation,color,label,shift in ((0,TEAL,"Same order",(4,7)),(1,RUST,"Crossed",(5,5))):
        points={}
        for age in AGES:
            rows=np.array([row[str(age)]["mean_two_hypothesis_scores"][orientation]
                           for row in groups["flexible"]])
            points[age]=rows[:,::-1] if orientation else rows
        trajectory=np.array([points[age].mean(0) for age in AGES])
        center.plot(*trajectory.T,lw=1.5,color=color)
        center.scatter(*trajectory[1:-1].T,color=color,s=12,zorder=3)
        center.scatter(*points[128].T,color=color,alpha=.28,s=21)
        center.scatter(*trajectory[0],edgecolor=color,facecolor="white",s=35,zorder=4)
        center.scatter(*trajectory[-1],color=color,edgecolor="white",s=54,zorder=5)
        center.annotate(label,trajectory[-1],xytext=shift,textcoords="offset points",fontsize=8,color=color)
    center.text(.23,7.45,"Crossed wins",color=RUST,fontsize=8.5)
    center.text(3.9,-.4,"Same order wins",color=TEAL,fontsize=8.5)

    flexible=[v for k,v in role["changes"].items() if k.endswith(":flexible")]
    metrics=[100*np.mean([v[name]["both_orders"][0] for v in flexible])
             for name in ("sham","exchange","remove_local","remove_ordinal")]
    bars=right.bar(range(4),metrics,color=[TEAL]*3+[GRAY],width=.69)
    right.set_xticks(range(4),["Synonym","Swap\nreferences","Remove\nlocal cues","Remove\nreferences"])
    right.tick_params(axis="x",labelsize=8)
    right.set_title("Which cue controls the choice?",loc="left",weight="bold",fontsize=12)
    right.set_ylabel("Perfect across both orders (%)")
    for bar,metric in zip(bars,metrics,strict=True):
        right.text(bar.get_x()+bar.get_width()/2,metric+1.7,f"{metric:.0f}%",
                   ha="center",fontsize=8.5,color=INK)
    for ax in (left,right):
        ax.set_ylim(0,109)
        ax.grid(axis="y",alpha=.22)
        ax.set_axisbelow(True)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.text(.065,.94,"Giving the reader both mappings lets it follow the reference",
             fontsize=20,weight="bold",color=INK,va="top")
    fig.text(.065,.85,"512 held HotpotQA article pairs, eight matched fits, and an unseen sentence form.",
             fontsize=11,va="top",color=GRAY)
    fig.text(.065,.105,"Shading spans the eight fits.",fontsize=9,color=GRAY)
    fig.text(.405,.105,"Open marker is before training.",fontsize=9,color=GRAY)
    fig.text(.405,.070,"Small endpoint dots are individual fits.",fontsize=9,color=GRAY)
    fig.text(.715,.105,"Swapping references changes the target.",fontsize=9,color=GRAY)
    for extension in ("png","pdf"):
        fig.savefig(output.with_suffix("."+extension),dpi=150,facecolor="white")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(json.loads(args.result.read_bytes()),args.output)
