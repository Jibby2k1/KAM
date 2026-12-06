"""Visualize the frozen reader on held reports and paired history edits."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(ax, rows, labels, colors, title, scale):
    for i,(row,color) in enumerate(zip(rows,colors)):
        gain=row["gain"]
        lo,hi=row["interval"]
        ax.errorbar(scale*gain,i,xerr=[[scale*(gain-lo)],[scale*(hi-gain)]],
                    fmt="o",markersize=6,capsize=4,linewidth=1.5,color=color)
    ax.set_yticks(range(len(rows)),labels)
    ax.axvline(0,color="#777783",linewidth=1)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.invert_yaxis()
    ax.set_title(title,loc="left",weight="bold")
    ax.set_xlabel("Gain (nats/token)" if scale==1 else "Gain (×0.001 nats/token)")


def plot(data,out):
    fig,(a,b)=plt.subplots(1,2,figsize=(13,4.35),layout="constrained",
                           gridspec_kw={"width_ratios":[1.1,1]})
    c=data["comparisons"]
    palette=["#126d87","#573b72","#735127"]
    draw(a,[c["full-over-short"],c["full-over-other"],c["full-over-same"]],
         ["Short context","History from another report","History from the same report"],
         palette,"Intact full context versus controls",1)
    draw(b,[c["paired-over-short"],c["paired-over-lexical"],c["paired-over-other"]],
         ["Short context","Lexical cache","Reader with another report"],
         palette,"Frozen reader at quarter strength",1000)
    fig.savefig(out,dpi=150)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.out)
