"""Plot paired selector improvements over the same-budget recency policy."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(s,out):
    fig,ax=plt.subplots(figsize=(9,3.8),layout="constrained")
    rows=s["comparisons"]
    for y,(budget,label) in enumerate((("one","One restored block"),("two","Two restored blocks"))):
        for offset,color,name,policy in ((-.13,"#996328","Recent-token overlap","lexical"),
                                         (.13,"#147085","Causal feedback","feedback")):
            r=rows[f"{policy}_{budget}_vs_recent"]
            x=r["gain"]
            low,high=r["interval"]
            ax.errorbar(x,y+offset,xerr=[[x-low],[high-x]],color=color,
                        fmt="o",capsize=4,markersize=6,linewidth=1.7,label=(name if y==0 else None))
    ax.set_yticks((0,1),("One restored block","Two restored blocks"))
    ax.invert_yaxis()
    ax.set_ylim(1.48,-.48)
    ax.set_xlabel("Gain over the same number of most recent blocks (nats/token)")
    ax.set_title("Previous-token feedback helps at the one-block budget",loc="left",weight="bold")
    ax.axvline(0,color="#777782",linewidth=1)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.2),ncol=2,frameon=False)
    fig.savefig(out,dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.out)
