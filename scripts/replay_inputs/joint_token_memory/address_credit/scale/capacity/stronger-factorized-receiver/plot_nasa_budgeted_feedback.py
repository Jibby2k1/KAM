"""Plot gains relative to fixed recency at different feedback observation budgets."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(summary,out):
    fig,ax=plt.subplots(figsize=(9.3,3.7),layout="constrained")
    policies=("observed","explore","one_probe","full_feedback")
    label=("Chosen block only","Chosen block with exploration","Chosen block and one probe",
           "All six blocks")
    colors=("#976538","#976538","#506b8e","#03717c")
    for i,(policy,color) in enumerate(zip(policies,colors)):
        row=summary["comparisons"][f"{policy}_vs_recent"]
        x=row["gain"]
        lo,hi=row["interval"]
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],color=color,fmt="o",markersize=6,
                    linewidth=1.7,capsize=4)
    ax.set_yticks(range(len(label)),label)
    ax.invert_yaxis()
    ax.set_xlabel("Gain over restoring only the most recent block (nats/token)")
    ax.set_title("Reducing feedback removes the one-block gain",loc="left",weight="bold")
    ax.axvline(0,color="#787885",linewidth=1)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out,dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.out)
