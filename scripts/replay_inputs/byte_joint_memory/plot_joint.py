"""Show learning curves, historical-test effects, and measured training time."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KEYS=("local","fixed","record","group","count")
LABELS=("Local","Fixed lexical","Record score","Grouped score","5-byte count")
COLORS=("#555555","#b28d59","#7794ad","#295f94","#a34d45")
AGES=(0,32,128,512)


def plot(root,data,out):
    fits=[json.loads(p.read_text())["mode_history"] for p in sorted(root.glob("fit-*.json"))]
    assert len(fits)==3
    fig,ax=plt.subplots(2,2,figsize=(11.5,6.8),layout="constrained")
    d,held,learn,elapsed=ax.ravel()
    for mode,label,c in zip(KEYS[:4],LABELS[:4],COLORS[:4]):
        array=np.asarray([[f[mode]["ages"][str(s)]["mean"] for s in AGES] for f in fits])
        d.plot(AGES,array.mean(0),"o-",color=c,lw=1.25,label=label)
        d.fill_between(AGES,array.min(0),array.max(0),color=c,alpha=.13)
        baseline=np.asarray([[f["fixed"]["ages"][str(s)]["mean"] for s in AGES] for f in fits])
        v=1000*(baseline-array)
        if mode in ("record","group"):
            linestyle = "^--" if mode=="record" else "o-"
            learn.plot(AGES,v.mean(0),linestyle,color=c,lw=1.1,label=label)
            learn.fill_between(AGES,v.min(0),v.max(0),color=c,alpha=.13)
        seconds=[f[mode]["train_seconds"] for f in fits]
        elapsed.errorbar([label],[np.mean(seconds)],yerr=[[np.mean(seconds)-min(seconds)],[max(seconds)-np.mean(seconds)]],
                         color=c,fmt="o",capsize=3)
    for i,(mode,c) in enumerate(zip(KEYS,COLORS)):
        row=list(data["seed_nll"][mode].values())
        held.scatter([i-.09,i,i+.09],row,s=18,color=c,alpha=.6)
        held.scatter([i],[np.mean(row)],s=46,color=c)
    held.set(xticks=range(5),xticklabels=LABELS)
    held.tick_params(axis="x",rotation=11)
    elapsed.tick_params(axis="x",rotation=10)
    d.set(xlabel="Optimizer updates",ylabel="Negative log likelihood (nats/byte)",title="Learning from the same text")
    d.legend(frameon=False,ncols=2,fontsize=8)
    held.set(ylabel="Negative log likelihood (nats/byte)",title="Historical WikiText test")
    learn.axhline(0,color=".6",lw=.9)
    learn.legend(frameon=False,ncols=2,fontsize=8)
    learn.set(xlabel="Optimizer updates",ylabel="Gain over fixed lexical (millinats/byte)",title="What learning adds to the fixed cache")
    elapsed.set(ylabel="Measured optimizer time (seconds)",title="Equal target count on Turin L4")
    for panel in ax.ravel():
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y",color=".9",lw=.5)
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fits",type=Path)
    p.add_argument("results",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(a.fits,json.loads(a.results.read_text()),a.out)
