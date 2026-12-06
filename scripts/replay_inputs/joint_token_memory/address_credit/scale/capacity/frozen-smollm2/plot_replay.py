"""Plot the opened-cohort contributions to the sealed next-token loss gap."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAIRS = ("dot-correct vs dot-nll", "product-correct vs product-nll",
         "product-correct vs dot-correct")
EVENTS = ("gained", "lost", "common_hit")
LEGEND = ("Gained hits", "Lost hits", "Shared hits")
ROLES = ("web", "policy")
COLORS = ("#188578", "#a45636", "#526d88")
LABELS = ("Correct cosine\nvs cosine NLL", "Correct product\nvs product NLL",
          "Correct product\nvs correct cosine")


def plot(data, output):
    fig, axes = plt.subplots(1,2,figsize=(11.2,5.8),sharey=True,facecolor="#f7f8f4")
    fig.subplots_adjust(left=.10,right=.96,top=.785,bottom=.23,wspace=.15)
    fig.text(.075,.922,"Which retrieved hits change the prediction?",fontsize=20,weight="bold",color="#253a4c")
    fig.text(.075,.862,"Frozen SmolLM2 · contribution per scored target · opened held cohorts",
             fontsize=11,color="#486173")
    handles = []
    slots = np.arange(len(PAIRS))
    for ax,role,title in zip(axes,ROLES,("FineWeb-Edu","Environment reports"),strict=True):
        records = data["roles"][role]["comparisons"]
        for event,offset,color,label in zip(EVENTS,(-.24,0,.24),COLORS,LEGEND,strict=True):
            vals = [records[p]["events"][event]["actual"] for p in PAIRS]
            est = np.array([v["point"] for v in vals]) * 1000
            intervals = np.array([v["interval"] for v in vals]) * 1000
            bars = ax.bar(slots+offset,est,width=.21,color=color,alpha=.88,label=label,zorder=3)
            ax.vlines(slots+offset,intervals[:,0],intervals[:,1],color=color,lw=1,zorder=4)
            if role == ROLES[0]:
                handles.append(bars)
        grand = [records[p]["overall"]["actual"]["point"]*1000 for p in PAIRS]
        h = ax.scatter(slots,grand,s=42,marker="D",color="#283947",zorder=5,label="Net gain")
        if role == ROLES[0]:
            handles.append(h)
        ax.set_title(title,loc="left",weight="bold",color="#283947",fontsize=13)
        ax.set_xticks(slots,labels=LABELS,fontsize=9)
        ax.set_facecolor("#f7f8f4")
        ax.axhline(0,color="#879694",linewidth=.8)
        ax.grid(axis="y",color="#dde6e1",linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("NLL gain (millinats per scored token)",fontsize=10,color="#283947")
    fig.legend(handles,[*LEGEND,"Net gain"],loc="lower center",bbox_to_anchor=(.52,.048),
               ncols=4,frameon=False)
    fig.savefig(output,dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    plot(json.loads(args.source.read_text()),args.output)
