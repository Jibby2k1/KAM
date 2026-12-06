"""Visualize the difference between membership loss and conditional token loss."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = (("support vs global", "Support vs global"), ("global vs lexical","Global vs lexical"),
        ("support vs lexical","Support vs lexical"))
COMPONENTS = (("event","Shortlist probability","#a65335"),("conditional","Conditional token probability","#177e73"))


def plot(data, output):
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(10.9,5.2),facecolor="#f7f8f5")
    fig.subplots_adjust(left=.10,right=.96,top=.75,bottom=.21,wspace=.20)
    fig.text(.075,.927,"Where the next-token loss difference comes from",color="#24394b",
             fontsize=19,weight="bold")
    fig.text(.075,.848,"Frozen cosine selector · score the shortlist event, then score the token within its branch",
             color="#4a6174",fontsize=11)
    x=np.arange(len(ARMS))
    handles=[]
    for pane,(role,title) in enumerate((("web","FineWeb-Edu"),("energy","UK energy reports"))):
        ax=axes[pane]
        record=data[role]["contrasts"]
        for (key,label,color),shift in zip(COMPONENTS,(-.145,.145),strict=True):
            tab=[record[arm][key] for arm,_ in ARMS]
            value=np.array([v["mean"] for v in tab])*1000
            bounds=np.array([v["interval"] for v in tab])*1000
            bar=ax.bar(x+shift,value,width=.26,color=color,zorder=3)
            ax.vlines(x+shift,bounds[:,0],bounds[:,1],color=color,lw=1,zorder=4)
            if pane==0:
                handles.append(bar)
        y=[record[arm]["nll"]["mean"]*1000 for arm,_ in ARMS]
        net=ax.scatter(x,y,marker="D",color="#24394b",s=34,zorder=5)
        if pane==0:
            handles.append(net)
        ax.set_title(title,loc="left",color="#24394b",weight="bold")
        ax.set_xticks(x,labels=[label.replace(" vs ","\nvs ") for _,label in ARMS],fontsize=10)
        ax.axhline(0,color="#869696",lw=.9)
        ax.set_facecolor("#f7f8f5")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dce8e3",linewidth=.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Gain (millinats per scored token)",color="#24394b")
    fig.legend(handles,[label for _,label,_ in COMPONENTS]+["Total"],frameon=False,ncols=3,
               loc="lower center",bbox_to_anchor=(.52,.045))
    fig.savefig(output,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    plot(json.loads(args.source.read_text()),args.destination)
