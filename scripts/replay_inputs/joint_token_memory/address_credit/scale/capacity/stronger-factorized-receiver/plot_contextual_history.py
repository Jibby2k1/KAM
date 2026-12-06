"""Plot contextual key/value likelihood and fixed-read interventions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS=("static/static","early/static","static/early","early/early")
LABELS=("Static keys and values","Contextual keys only","Contextual values only",
        "Contextual keys and values")


def show(ax, summary, effects, labels, title, colors):
    for i, (key, color) in enumerate(zip(effects,colors)):
        row=summary["comparisons"][key]
        x=row["gain"]
        lo,hi=row["interval"]
        ax.errorbar(1000*x,i,xerr=[[1000*(x-lo)],[1000*(hi-x)]],
                    color=color,fmt="o",markersize=6,capsize=4,linewidth=1.5)
    ax.set_title(title,loc="left",weight="bold")
    ax.set_yticks(range(len(effects)),labels)
    ax.invert_yaxis()
    ax.axvline(0,color="#777783",linewidth=1)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    ax.set_xlabel("Gain (×0.001 nats/token)")


def plot(summary,out):
    fig,(a,b)=plt.subplots(1,2,figsize=(12.7,4.3),layout="constrained",
                            gridspec_kw={"width_ratios":[1.0,1.0]})
    show(a,summary,[f"{arm} vs short" for arm in ARMS],LABELS,
         "Intact text at quarter strength",["#666d80","#3d576c","#07778a","#684c7d"])
    show(b,summary,[f"early/early {name}" for name in ("symmetric key","symmetric value","wrong-both")],
         ["Replace keys","Replace values","Replace both"],
         "Break the fully contextual read",["#3d576c","#07778a","#684c7d"])
    fig.savefig(out,dpi=155)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.out)
