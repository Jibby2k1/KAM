"""Plot natural byte cue geometry and the effect of clipping only the recurrent state."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def geometry(summary,destination):
    paper="#fcfbf7"
    ink="#172738"
    teal="#00736d"
    slate="#52718d"
    fig, (left,right)=plt.subplots(1,2,figsize=(11.4,4.6),facecolor=paper)
    fig.subplots_adjust(left=.085,right=.972,top=.73,bottom=.2,wspace=.29)
    fig.text(.081,.94,"How much earlier text reaches the learned recurrent state?",
             fontsize=17.5,fontweight="bold",color=ink,va="top")
    fig.text(.081,.854,"Widened dot with a GRU front end. Three paired fits on held WikiText articles.",
             fontsize=10,color="#496370",va="top")
    for ax in (left,right):
        ax.set_facecolor(paper)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dce2df",linewidth=.7)
    epochs=("64","256","1024","4096")
    xs=np.arange(len(epochs))
    for name,title,color in (("cue_distance","Edit repeated word",teal),("sham_distance","Edit nearby word",slate)):
        ratios=[]
        for z in epochs:
            row=summary["endpoints"]["recurrent/dot"][z]["cue_loss_or_distance_per_byte"]
            ratios.append(np.array(row[name]["by_seed"])/np.array(row["state_norm"]["by_seed"])*1e6)
        value=np.array(ratios)
        left.plot(xs,value.mean(1),"o-",lw=2,ms=4.6,color=color,label=title)
        for i,v in enumerate(value.T):
            left.scatter(xs+(i-1)*.04,v,color=color,alpha=.38,s=13)
    left.set_title("Change in state at the word",loc="left",fontsize=11,fontweight="bold")
    left.set_xticks(xs,("64","256","1,024","4,096"))
    left.set_ylabel("State distance (millionths of state norm)")
    left.legend(loc="best",fontsize=8.5,frameon=False)
    zs=("256","1024","4096")
    xs=np.arange(len(zs))
    for cap,title,color in (("16","Last 16 bytes",teal),("32","Last 32 bytes",slate)):
        value=1e3*np.array([summary["history_effects"][f"dot/{z}"][cap]["final96"]["by_seed"] for z in zs])
        right.plot(xs,value.mean(1),"o-",lw=2,ms=4.6,color=color,label=title)
        for i,v in enumerate(value.T):
            right.scatter(xs+(i-1)*.04,v,color=color,alpha=.38,s=13)
    right.set_title("Loss after limiting the state history",loc="left",fontsize=11,fontweight="bold")
    right.set_xticks(xs,("256","1,024","4,096"))
    right.axhline(0,color="#819eaa",lw=.75)
    right.set_ylabel("Change on final 96 targets (millinats/byte)")
    right.legend(loc="best",fontsize=8.5,frameon=False)
    for a in (left,right):
        a.set_xlabel("Optimizer updates")
    fig.text(.085,.053,"The attention layers see the full sequence in the history intervention.",
             color="#496370",fontsize=9.2)
    fig.savefig(destination,dpi=180,facecolor=paper)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    geometry(json.loads(a.summary.read_text()),a.figure)
