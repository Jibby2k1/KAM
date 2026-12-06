"""Report the fresh likelihood test and opened directional intervention."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot import ARMS


def score_view(ax, panels):
    x=np.arange(len(ARMS))
    for key,label,mark,offset,color in (("book","Books","o",-.10,"#176d74"),("fr","Federal Register","D",.10,"#ac5636")):
        values=[panels[key]["arms"][a]["ppl"] for a in ARMS]
        ax.scatter(x+offset,values,marker=mark,color=color,s=48,label=label,zorder=3)
    ax.set_xticks(x,[v[0] for v in ARMS.values()],rotation=27,ha="right")
    ax.set(title="A. Perplexity on fresh sources",ylabel="Perplexity (log scale)",yscale="log")
    ax.set_yticks([350,500,750,1000,1500,1900],["350","500","750","1,000","1,500","1,900"])
    ax.legend(frameon=False,fontsize=9)


def memory_view(ax, panels):
    y=np.arange(3)
    arms=("wider_lexical","silu","product")
    for key,mark,offset,color in (("book","o",-.10,"#176d74"),("fr","D",.10,"#ac5636")):
        for i,arm in enumerate(arms):
            a=panels[key]["comparison"][arm]["nll"]
            lo,hi=a["seed_and_group_ci"]
            ax.hlines(y[i]+offset,lo,hi,color=color,linewidth=1.5)
            ax.scatter(a["mean"],y[i]+offset,marker=mark,color=color,s=32,zorder=3)
    ax.set(title="B. Dot within the memory arms",xlabel="Dot loss reduction (nats/token)",
           yticks=y,yticklabels=[ARMS[a][0] for a in arms],ylim=(2.45,-.45))
    ax.axvline(0,color="#64748b",linestyle="--",linewidth=1)


def intervention_view(ax, intervention):
    keys=("common","full","residual","random_sham_mean","shift")
    label=("Common direction only","Full dot score","Query residual only","Random direction removed","Shifted candidate positions")
    palette=("#8b9ca8","#27566a","#107976","#8b9ca8","#8b9ca8")
    m=intervention["means"]
    sham=np.mean([m[a]["novel"] for a in m if a.startswith("sham_")])
    values=[m[k]["novel"] if k in m else sham for k in keys]
    y=np.arange(len(keys))
    ax.barh(y,np.asarray(values)*100,color=palette,height=.62)
    ax.set_yticks(y,label)
    ax.invert_yaxis()
    ax.set(title="C. Opened selector intervention",xlabel="Correct recovery on lexical misses (%)",xlim=(0,19.3))
    for i,v in enumerate(values):
        ax.text(v*100+.25,i,f"{v:.1%}",va="center",fontsize=10)


def draw(transfer, intervention, out):
    fig,axes=plt.subplots(1,3,figsize=(14.6,4.55),layout="constrained")
    score_view(axes[0],transfer["panels"])
    memory_view(axes[1],transfer["panels"])
    intervention_view(axes[2],intervention)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x" if ax is not axes[0] else "y",alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle("Fresh likelihood and a controlled change to the retrieval direction",fontsize=17,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("transfer",type=Path)
    p.add_argument("common",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(json.loads(a.transfer.read_text()),json.loads(a.common.read_text()),a.out)
