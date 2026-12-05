"""Show seed dependence in the independent forced-address intervention."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report import ARMS, LABELS, COLORS


def draw(source,output):
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.8),layout="constrained",sharex=True)
    for block,ax in enumerate(axes,1):
        for y,arm in enumerate(ARMS):
            result=source["arms"][arm]["address"][str(block)]["1"]["target_minus_sham_accuracy"]
            vals=[p*100 for p in result["seed_values"]]
            ax.hlines(y,min(vals),max(vals),color=COLORS[arm],alpha=.47,lw=1.5)
            ax.scatter(vals,[y]*len(vals),s=24,color=COLORS[arm],edgecolor="white",linewidth=.3,zorder=2)
            ax.scatter([result["mean"]*100],[y],s=51,facecolor="white",edgecolor=COLORS[arm],
                       linewidth=1.5,marker="D",zorder=3)
        ax.axvline(0,color="#bac3cf",ls="--",lw=1)
        ax.set(yticks=range(len(ARMS)),yticklabels=[LABELS[a] for a in ARMS],
               xlabel="Gold-slot accuracy minus sham (percentage points)",
               title=f"Force the read in block {block}",ylim=(len(ARMS)-.4,-.6),xlim=(-63,66))
        ax.title.set(fontweight="bold",color="#182842")
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("The frozen reader sometimes uses the correct slot",fontweight="bold",
                 fontsize=19,color="#182842")
    fig.savefig(output,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    draw(json.loads(a.summary.read_text()),a.figure)
