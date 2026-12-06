"""Show the registered fresh test without hiding seed sensitivity."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROLES=(("book","Books"),("fr","Federal Register"))
COLORS={"dot":"#60768c","sham":"#a2643d","wider_lexical":"#187972"}
NAMES={"dot":"NLL-only dot","sham":"Age-preserving sham","wider_lexical":"Wider lexical"}


def draw(report, reference, out):
    fig,axes=plt.subplots(1,2,figsize=(11.9,4.4),layout="constrained")
    probes=(("eligible_gain","Recovering eligible lexical misses","Gain in recovery (percentage points)",100),
            ("loss_gain","Next-token prediction","Loss reduction (nats/token)",1))
    for i,(name,title,label,scale) in enumerate(probes):
        ax=axes[i]
        for j,(role,_) in enumerate(ROLES):
            for k,arm in enumerate(NAMES):
                point=(reference[role] if arm=="wider_lexical" else report["roles"][role]["comparisons"][arm])[name]
                y=j+(k-1)*.23
                lo,hi=point["source_seed_ci"]
                color=COLORS[arm]
                ax.hlines(y,lo*scale,hi*scale,color=color,linewidth=1.3)
                lo_s,hi_s=point["source_ci"]
                ax.hlines(y,lo_s*scale,hi_s*scale,color=color,linewidth=3)
                ax.scatter(point["mean"]*scale,y,s=34,color=color,zorder=4,label=NAMES[arm] if j==0 else None)
        ax.axvline(0,color="#64748b",linewidth=1,linestyle="--")
        ax.set(title=title,xlabel=label,yticks=np.arange(2),yticklabels=[x[1] for x in ROLES],ylim=(1.56,-.49))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x",alpha=.16)
        ax.set_axisbelow(True)
    axes[0].legend(loc="lower right", frameon=False,fontsize=9)
    fig.suptitle("Correct address supervision on new source groups",fontsize=18,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(json.loads(a.summary.read_text()),json.loads(a.reference.read_text())["comparisons"],a.out)
