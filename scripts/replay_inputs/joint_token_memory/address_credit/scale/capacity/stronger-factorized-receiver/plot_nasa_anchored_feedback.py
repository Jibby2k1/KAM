"""Compare two-observation selectors with fixed recency and a delayed reference."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(data,out):
    fig,ax=plt.subplots(figsize=(9,3.8),layout="constrained")
    selections=(
        ("anchor vs recent","Same-token anchor","#176b7d"),
        ("delayed vs recent","Previous-token anchor","#9a6434"),
        ("periodic vs recent","Same-token anchor with periodic probing","#506b8a"),
        ("anchor vs delayed","Same-token over previous-token anchor","#176b7d"),
    )
    for i,(key,name,color) in enumerate(selections):
        row=data["comparisons"][key]
        x=row["gain"]
        lo,hi=row["interval"]
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt="o",color=color,capsize=4,
                    markersize=6,linewidth=1.6)
    labels=[name for _,name,_ in selections]
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.axhline(2.5,color="#a0a0a9",linewidth=.7)
    ax.axvline(0,color="#777786",linewidth=1)
    ax.grid(axis="x",alpha=.21)
    ax.set_title("Paired feedback under a two-observation budget",loc="left",weight="bold")
    ax.set_xlabel("Gain over fixed recency (top three) or delayed feedback (bottom), nats/token")
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out,dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.out)
