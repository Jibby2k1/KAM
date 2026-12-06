"""Compare held-text likelihood, recovery and read increments in the same checkpoints."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROLES = ("native", "book", "fr", "rust", "go")
LABELS = ("FineWeb-Edu · fresh", "Books · opened", "Federal Register · opened",
          "Rust · fresh", "Go · fresh")
WIDTHS = ("192", "288")
METRICS = (
    ("likelihood", "Intact next-token prediction", "NLL gain (nats/token)", 1),
    ("eligible_recovery", "Correct-token retrieval", "Recovery gain (percentage points)", 100),
    ("geometric_read", "Increment from geometric read", "NLL gain (nats/token)", 1),
)


def panels(capacity, manuals):
    native = capacity["panels"]
    outside = manuals["results"]
    return {r: {w: (native[r]["ages"]["12288"]["within"][w] if r in native
                    else outside[r]["all"][w]) for w in WIDTHS} for r in ROLES}


def draw(rows, path):
    fig, axes = plt.subplots(1,3,figsize=(12.7,4.3),sharey=True,layout="constrained")
    y = np.arange(len(ROLES))
    for ax,(key,title,unit,scale) in zip(axes,METRICS,strict=True):
        for i,(w,color) in enumerate(zip(WIDTHS,("#146f77","#ae6340"),strict=True)):
            vals=[rows[r][w]["contrasts"]["dot"][key] for r in ROLES]
            means=np.array([t["mean"] for t in vals])*scale
            lo,hi=np.asarray([t["source_seed_ci"] for t in vals]).T*scale
            shifted=y+(i-.5)*.24
            ax.hlines(shifted,lo,hi,color=color,linewidth=1.8)
            ax.scatter(means,shifted,color=color,s=27,label=f"Width {w}",zorder=3)
        ax.axvline(0,linestyle="--",color="#777",linewidth=1.)
        ax.set_yticks(y,LABELS)
        ax.set_title(title)
        ax.set_xlabel(unit)
        ax.grid(axis="x",alpha=.19)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].invert_yaxis()
    handles, names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="outside lower center",ncols=2,frameon=False)
    fig.suptitle("What improves with correct address labels across five sources?",fontsize=16)
    fig.savefig(path,dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    args=p.parse_args()
    root=Path(__file__).resolve().parent.parent
    rows=panels(json.loads((root/"summary.json").read_text()),
                json.loads((root/"manuals"/"summary.json").read_text()))
    draw(rows,args.output)
