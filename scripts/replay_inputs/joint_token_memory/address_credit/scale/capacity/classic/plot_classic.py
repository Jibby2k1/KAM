"""Show seed- and item-paired effects on the five fixed capability metrics."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

WIDTHS = ("192","288")
ROWS = (
    ("lambada","exact_greedy","LAMBADA exact"),
    ("hellaswag","sum_choice","HellaSwag summed"),
    ("hellaswag","char_choice","HellaSwag per character"),
    ("arc_easy","sum_choice","ARC-Easy summed"),
    ("arc_easy","char_choice","ARC-Easy per character"),
)
REFS = (
    ("dot","NLL-only dot","#185c7b"),("sham","Age-shifted labels","#ae5a2a"),
    ("wider_lexical","Wider lexical","#278161"),
)


def draw(data,output):
    fig,axes=plt.subplots(1,2,figsize=(9.4,4.1),layout="constrained",sharex=True,sharey=True)
    for w,ax in zip(WIDTHS,axes,strict=True):
        ax.set_title(f"Decoder width {w}",fontweight="bold")
        ax.axvline(0,color="#8b959e",linewidth=1)
        for r,(task,m,label) in enumerate(ROWS):
            z=data["tasks"][task]["results"][m]["positive_deltas"][w]
            for i,(control,description,color) in enumerate(REFS):
                d=z[control]
                lo,hi=[100*v for v in d["source_seed_ci"]]
                y=r+(i-1)*.20
                ax.hlines(y,lo,hi,color=color,linewidth=1.5)
                ax.plot(100*d["mean"],y,"o",markersize=4,color=color,label=description if r==0 else None)
        ax.set_yticks(range(len(ROWS)),[v[-1] for v in ROWS])
        ax.set_ylim(len(ROWS)-.5,-.52)
        ax.set_xlabel("Correct-label accuracy gain (percentage points)")
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",frameon=False,ncols=3)
    fig.suptitle("Matched capability checks at 12.58 million training targets",fontsize=14,fontweight="bold")
    fig.savefig(output,dpi=185,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    draw(json.loads(a.summary.read_text()),a.figure)
