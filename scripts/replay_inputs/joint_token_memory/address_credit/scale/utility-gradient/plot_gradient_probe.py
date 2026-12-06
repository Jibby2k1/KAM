"""Visualize archived score-gradient norms under original or shuffled weighting."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(report, path):
    ages = report["ages"]
    ordered = sorted(ages,key=int)
    x = np.asarray([int(t)*1024/1e6 for t in ordered])
    fig, axes = plt.subplots(1,2,figsize=(10.1,3.9),layout="constrained")
    labels = (("utility_squared","Utility assignment","#1b716f"),
              ("shuffle_expected_squared","Expected shuffled assignment¹","#ab6246"))
    for field,label,color in labels:
        key = "norm_ratio" if field=="utility_squared" else "shuffle_rms_ratio"
        means = [ages[a][key] for a in ordered]
        seed = np.array([[np.sqrt(s[field]/s["stock_squared"]) for s in ages[a]["by_seed"]]
                         for a in ordered])
        axes[0].fill_between(x,seed.min(1),seed.max(1),alpha=.15,color=color)
        axes[0].plot(x,means,"o-",color=color,label=label)
    axes[0].axhline(1.,color="#777",linestyle="--",linewidth=1,label="Original credit")
    axes[0].set_ylabel("Relative score-gradient norm")
    axes[0].legend(loc="best",frameon=False,fontsize=9)
    baseline = [ages[a]["sums"]["stock_squared"] for a in ordered]
    covariance = [ages[a]["sums"]["covariance"]/b for a,b in zip(ordered,baseline,strict=True)]
    shuffle = [(ages[a]["sums"]["shuffle_expected_squared"]-b)/b for a,b in zip(ordered,baseline,strict=True)]
    axes[1].stackplot(x,shuffle,covariance,colors=("#ab6246","#1b716f"),alpha=.85,
                      labels=("Weight variation","Weight alignment with row gradients"))
    axes[1].set_ylabel("Extra squared norm / original squared norm")
    axes[1].set_ylim(bottom=0)
    axes[1].legend(loc="best",frameon=False,fontsize=9)
    for ax in axes:
        ax.set_xlabel("Training targets (millions)")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Utility weights concentrate on rows with larger gradients",fontsize=15)
    fig.supxlabel("¹ Square root of the expected squared norm under an ideal uniform shuffle.",fontsize=9)
    fig.savefig(path,dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("summary",type=Path)
    a.add_argument("figure",type=Path)
    args=a.parse_args()
    plot(json.loads(args.summary.read_text()),args.figure)
