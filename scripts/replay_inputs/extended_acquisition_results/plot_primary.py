"""Plot held results from signed six-skill aggregate metrics."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot(source, output):
    data = json.loads(source.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.65))
    color, muted, gray = "#195e72", "#617380", "#d1dce0"
    fig.patch.set_facecolor("#f9fbfc")
    for axis, (item,title,units,gate,span) in zip(axes,[
        ("hidden-regime","Hidden regime","Excess log loss (nats)",-.01,(-.013,.009)),
        ("unseen-regression","Unseen function","Normalized squared error",-.03,(-.27,.065))
    ]):
        m = data["primary"][item]
        axis.set_title(title, loc="left", color="#12313f", fontsize=13, fontweight="bold")
        axis.axvline(0, color=muted, linewidth=1.2)
        axis.axvline(gate, color="#a76833", linestyle="--", linewidth=1, alpha=.85)
        axis.axvspan(span[0],0,color="#edf5f6",zorder=0)
        lo,hi = m["paired_seed_and_episode_interval"]
        axis.hlines(.30,lo,hi,color=color,linewidth=3,zorder=3)
        axis.plot(m["delta"],.30,"o",markersize=7,color=color,zorder=4)
        axis.scatter(m["per_seed"],[.64,.74,.58,.68,.80],color=muted,s=25,zorder=3)
        axis.set(xlim=span,ylim=(0,1),yticks=[],xlabel=units)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.tick_params(axis="x", colors=muted, labelsize=9)
        axis.xaxis.label.set_color(muted)
        axis.set_facecolor("white")
        for spine in ("top","left","right"):
            axis.spines[spine].set_visible(False)
        axis.spines["bottom"].set_color(gray)
    fig.text(.075,.96,"Held transfer at 80 tokens",fontsize=20,fontweight="bold",color="#12313f",va="top")
    fig.text(.075,.85,"Learned bank minus widened dot  ·  Lower favors the learned bank",fontsize=11,color=muted,va="top")
    fig.text(.075,.078,"Upper dots are the five paired seeds. Lower dot and bar show the mean and paired 95% interval.",fontsize=9,color=muted)
    fig.text(.075,.032,"Dashed lines mark the registered practical margins. Both intervals cross zero.",fontsize=9,color=muted)
    fig.subplots_adjust(left=.075,right=.972,bottom=.24,top=.73,wspace=.24)
    fig.savefig(output,dpi=160,bbox_inches="tight",pad_inches=.18)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--source",type=Path,required=True)
    args.add_argument("--output",type=Path,required=True)
    settings = args.parse_args()
    plot(settings.source,settings.output)
