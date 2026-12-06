"""Show how much of the full-context advantage different block choices recover."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

POLICIES=("mean","lexical","dot","oracle")
LABELS=("Uniform block choice","Recent-token overlap","Short-state dot product",
        "Gold-token oracle")
COLORS=("#73778b","#145a78","#246d69","#93602e")


def plot(summary,out):
    figure, (one,two)=plt.subplots(1,2,figsize=(12,4),sharey=True,layout="constrained")
    for panel,dose,label in [(one,"one","Restore one block"),(two,"two","Restore two blocks")]:
        for i,(name,color) in enumerate(zip(POLICIES,COLORS)):
            row=summary["contrasts"][f"{name}_{dose}"]
            mid=row["relative_to_intact"]
            lo,hi=row["relative_interval"]
            panel.errorbar(mid,i,xerr=[[mid-lo],[hi-mid]],fmt="o",markersize=6,color=color,
                           linewidth=1.6,capsize=4)
        panel.set_yticks(range(len(POLICIES)),LABELS)
        panel.set_title(label,loc="left",weight="bold")
        panel.xaxis.set_major_formatter(PercentFormatter(1.0))
        panel.set_xlabel("Recovered share of intact-context gain")
        panel.axvline(0,color="#a0a0a9",linewidth=1)
        panel.axvline(1,color="#85818c",linestyle="--",linewidth=1)
        panel.grid(axis="x",alpha=.2)
        panel.spines[["top","right"]].set_visible(False)
    one.invert_yaxis()
    lo=min(ax.get_xlim()[0] for ax in (one,two))
    hi=max(ax.get_xlim()[1] for ax in (one,two))
    for ax in (one,two):
        ax.set_xlim(lo,hi)
    figure.savefig(out,dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.out)
