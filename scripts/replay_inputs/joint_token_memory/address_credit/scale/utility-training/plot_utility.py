"""Plot matched held likelihood and recovery with training trajectories."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECTS = ("numpy", "postgres")
PAIRS = (("fixed_vs_original", "Norm-matched vs original", "#196e77"),
         ("fixed_vs_shuffled", "Norm-matched vs shuffled", "#995e7f"),
         ("utility_vs_original", "Unscaled vs original", "#ae6548"),
         ("utility_vs_shuffled", "Unscaled vs shuffled", "#4c7955"))


def plot(report, output):
    panels = report["panels"]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.3), layout="constrained")
    for column, (metric, title, unit, scale) in enumerate((
        ("likelihood", "Held likelihood", "Gain (nats/token)", 1),
        ("eligible_recovery", "Held retrieval", "Gain (percentage points)", 100),
    )):
        upper, lower = axes[:, column]
        y = np.arange(len(PROJECTS))
        for i, (name, label, color) in enumerate(PAIRS):
            held = [panels[r]["contrasts"][name][metric] for r in PROJECTS]
            points = np.asarray([p["mean"] for p in held]) * scale
            lo, hi = np.asarray([p["source_seed_ci"] for p in held]).T * scale
            offset = y + (i - 1.5)*.16
            upper.hlines(offset,lo,hi,color=color,linewidth=1.6)
            upper.scatter(points,offset,color=color,s=25,zorder=3)
            native = panels["native"]
            steps = sorted(native, key=int)
            z = [native[t]["contrasts"][name][metric] for t in steps]
            x = [int(t)*1024/1e6 for t in steps]
            mean = np.asarray([p["mean"] for p in z])*scale
            low, high = np.asarray([p["source_seed_ci"] for p in z]).T*scale
            lower.fill_between(x,low,high,color=color,alpha=.12)
            lower.plot(x,mean,"o-",color=color,label=label)
        upper.axvline(0,color="#83898c",linewidth=1)
        upper.set_ylim(1.5,-.5)
        upper.set_yticks(y,["NumPy","PostgreSQL"])
        upper.set_title(title)
        upper.set_xlabel(unit)
        lower.axhline(0,color="#83898c",linewidth=1)
        lower.set_ylabel(unit)
        lower.set_xlabel("Training targets (millions)")
        lower.set_title(f"Opened FineWeb-Edu · {title.lower()}")
        for ax in (upper,lower):
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.16)
    handles, labels = axes[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",frameon=False,ncols=2)
    fig.suptitle("Can training favor useful geometric hits?", fontsize=16)
    fig.savefig(output,dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_text()),a.figure)
