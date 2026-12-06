"""Plot the prespecified cosine comparison and empirical movement check."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

LABELS = ("Matched global", "Matched sharpening", "Untouched lexical", "Wide lexical")
KEYS = ("global", "sharpen", "lexical", "wide")
COHORTS = (("web", "FineWeb-Edu", "#266089"), ("energy", "UK energy reports", "#a35233"))
INK = "#25394d"


def plot(data, output):
    fig, (ax, tv) = plt.subplots(1, 2, figsize=(11.4, 5), gridspec_kw={"width_ratios": [1.4,1]},
                                facecolor="#f7f8f5")
    fig.subplots_adjust(left=.17, right=.96, top=.73, bottom=.22, wspace=.40)
    fig.text(.07,.925,"Moving probability only among retrieved tokens",color=INK,fontsize=19,weight="bold")
    fig.text(.07,.852,"Frozen SmolLM2 · cosine selector trained with correct labels · two independent held sources",
             fontsize=11,color="#4b6172")
    slots=np.arange(len(KEYS))[::-1]
    handles=[]
    for (role, label, color), off in zip(COHORTS,(.13,-.13),strict=True):
        record=data["roles"][role]["variants"]["dot-correct"]
        handles.append(Line2D([],[],marker="o",lw=1.5,color=color,label=label))
        for y,key in zip(slots+off,KEYS,strict=True):
            c=record["contrasts"][key]
            ax.hlines(y,*c["interval"],color=color,lw=2)
            ax.scatter(c["gain"],y,color=color,s=35,zorder=3)
        x=np.arange(3)+1+off
        names=("global","sharpen","support")
        tv.plot(x,[record["modes"][k]["mean_tv"] for k in names],color=color,marker="o",linewidth=1.8)
    ax.axvline(0,color="#84918b",lw=1)
    ax.axvline(data["required_gain"],color="#a7b8b3",lw=1.3,linestyle="--")
    ax.set_yticks(slots,labels=LABELS,color=INK)
    ax.set_xlabel("Gain over comparator (nats/token)", color=INK)
    ax.set_title("Loss difference",loc="left",weight="bold",color=INK)
    tv.set_xticks((1,2,3),labels=("Global","Sharpen","Support"))
    tv.set_ylabel("Mean total variation from lexical",color=INK)
    tv.set_title("Probability moved on held text",loc="left",weight="bold",color=INK)
    for pane in (ax,tv):
        pane.spines[["top","right"]].set_visible(False)
        pane.set_facecolor("#f7f8f5")
        pane.grid(axis="y",color="#dde7e1",linewidth=.8)
        pane.set_axisbelow(True)
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.035),ncols=2,frameon=False)
    fig.savefig(output,dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    plot(json.loads(args.source.read_text()),args.output)
