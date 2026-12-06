"""Plot relative score error and hard retrieval for the same retained ranks."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

WIDTHS = ("192","288")
METHODS = (
    ("moment","Score-moment factors","#206c61"),
    ("pca","Key PCA","#974921"),
    ("random","Random subspace","#65707b"),
)
METRICS = (
    ("relative_score_error","Squared score error\n(% of reference energy)"),
    ("slot_retention","Original far slots retained (%)"),
    ("recovery","Eligible targets recovered (%)"),
)


def draw(result,output):
    final={w:result["results"][w]["positive"]["12288"]["far"]["rank"] for w in WIDTHS}
    shown=[2,4,8,16,48]
    fig,axes=plt.subplots(3,2,figsize=(9.8,8),layout="constrained",sharex=True,sharey="row")
    for col,width in enumerate(WIDTHS):
        axes[0,col].set_title(f"Decoder width {width}",fontweight="bold")
        stats=final[width]
        for row,(stat,name) in enumerate(METRICS):
            ax=axes[row,col]
            full=stats["full"][stat]*100
            ax.axhline(full,color="#96a0a7",linewidth=1.,linestyle=":",label="Full 48-dimensional score")
            for key,text,color in METHODS:
                data=[stats[str(r)][key][stat]*100 for r in shown[:-1]]
                ax.plot(shown[:-1],data,"o-",color=color,label=text,markersize=4)
            ax.scatter(shown[-1],full,marker="D",color="#3c4b58",s=25,zorder=4)
            if col==0:
                ax.set_ylabel(name)
            ax.set_xscale("log",base=2)
            if row==2:
                ax.set_xlabel("Retained score dimensions")
                ax.set_xticks(shown,[str(r) for r in shown])
            ax.grid(axis="y",alpha=.15)
            ax.spines[["top","right"]].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=2,frameon=False)
    fig.suptitle("Low-rank score approximations and the distant shortlist",fontweight="bold",fontsize=15)
    fig.savefig(output,dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("summary",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    draw(json.loads(a.summary.read_text()),a.output)
