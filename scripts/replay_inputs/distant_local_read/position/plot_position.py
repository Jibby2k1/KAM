"""Show absolute offset sensitivity and fixed-length prefix perturbations."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(report,out):
    fig,(left,right)=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for j,(m,label,color) in enumerate((("distil","DistilGPT-2","#275d8d"),("neo","GPT-Neo","#b8794a"))):
        t=report["models"][m]["summary"]["all"]
        offsets=np.array([0,64,128,256,384])
        parts=[t[f"offset{k}_vs_native128"] for k in offsets[1:]]
        gain=np.array([0.,*[v["nll_increase"] for v in parts]])
        lo=np.array([0.,*[v["ci95"][0] for v in parts]])
        hi=np.array([0.,*[v["ci95"][1] for v in parts]])
        left.plot(offsets,gain,"o-",color=color,label=label)
        left.fill_between(offsets,lo,hi,color=color,alpha=.15)
        edits=[t[u] for u in ("donor_vs_native512","reordered_vs_native512")]
        y=np.array([v["nll_increase"] for v in edits])
        bands=np.array([v["ci95"] for v in edits]).T
        right.errorbar(np.arange(2)+(.5-j)*.15,y,yerr=np.abs(bands-y),
                       fmt="o",color=color,capsize=3)
    left.set(title="Same 128 tokens, shifted positions",xlabel="Absolute index of first token",
             ylabel="Loss increase vs. native 128 (nats/token)")
    left.legend(frameon=False)
    right.set(title="Different prefix at the same 512 positions",xticks=(0,1),
              xticklabels=("Earlier donor","Reorder old blocks"),ylabel="Loss increase vs. native 512 (nats/token)")
    for ax in (left,right):
        ax.axhline(0,color=".65",lw=.8)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color=".92",lw=.65)
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("out")
    a=p.parse_args()
    with open(a.results) as f:
        render(json.load(f),a.out)
