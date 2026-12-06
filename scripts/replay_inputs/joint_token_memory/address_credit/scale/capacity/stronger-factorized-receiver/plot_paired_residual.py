"""Plot the effects of learning from paired teacher state changes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def axis_panel(ax, rows, labels, title, xlabel, scale=1):
    colors = ("#166d8b","#956329","#3d5471")
    for i,(row,color) in enumerate(zip(rows,colors)):
        gain = row["gain"]
        low,high = row["interval"]
        ax.errorbar(scale*gain,i,xerr=[[scale*(gain-low)],[scale*(high-gain)]],
                    color=color,fmt="o",markersize=6, capsize=4,linewidth=1.6)
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.axvline(0,color="#777780",linewidth=1)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_title(title,loc="left",weight="bold")
    ax.set_xlabel(xlabel)


def plot(data, output):
    fig,(left,right)=plt.subplots(1,2,figsize=(12.3,3.7),layout="constrained",
                                  gridspec_kw={"width_ratios":[1.05,1.1]})
    likelihood = data["comparisons"]
    short = "short/0.0"
    level = "level/0.25"
    sham = "incorrect/0.25"
    axis_panel(left,[likelihood[f"{base} minus paired/0.25"] for base in (level,sham,short)],
               ["Level-only fit","Shuffled-pair fit","Untouched model"],"Ordinary likelihood",
               "Gain of correctly paired fit (×0.001 nats/token)",scale=1000)
    rotation=data["interventions"]["rotate"]["contrasts"]
    axis_panel(right,[rotation[f"paired minus {arm}"] for arm in ("level","incorrect")],
               ["Level-only fit","Shuffled-pair fit"],"Alignment on unseen edits",
               "Change in mean teacher cosine")
    fig.savefig(output,dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.out)
