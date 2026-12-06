"""Track subword prefix geometry against untrained and raw-token baselines."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

SEEDS=(220517,220531,220549)
AGES=("0","64","256","1024","2048")


def load(path):
    return json.loads(path.read_text())


def draw(run,out):
    fig,axs=plt.subplots(1,3,figsize=(11.7,3.6),layout="constrained")
    raw=load(run/"raw-geometry.json")
    palette=["#256d83","#715580","#a25e40"]
    for seed,color in zip(SEEDS,palette,strict=True):
        d=load(run/f"geometry-{seed}.json")
        assert d["seal"]==raw["seal"]
        rows=[d["ages"][a] for a in AGES]
        axs[0].plot([v["effective_dimension"] for v in rows],"o-",ms=4,color=color,label=str(seed))
        axs[1].plot([v["margin"] for v in rows],"o-",ms=4,color=color)
        axs[2].plot([100*v["neighbor"]["full"]["agreement"] for v in rows],"o-",ms=4,color=color)
    axs[0].set(title="Effective dimension",ylabel="Covariance participation ratio",ylim=(0,80))
    axs[1].set(title="Correct minus rival cosine",ylabel="Mean cosine margin")
    axs[1].axhline(0,color="#687783",lw=.8)
    axs[2].set(title="Matched-token neighbor agreement",ylabel="Agreement (%)",ylim=(44,72))
    axs[2].axhline(100*raw["count_neighbor"],color="#2f3338",ls="--",lw=1,label="Raw token histogram")
    for a in axs:
        a.set(xticks=range(5),xticklabels=("0","64","256","1,024","2,048"),xlabel="Optimizer steps")
        a.spines[["right","top"]].set_visible(False)
        a.grid(axis="y",alpha=.18)
    axs[0].legend(frameon=False,fontsize=8)
    axs[2].legend(frameon=False,fontsize=8,loc="lower left")
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    draw(a.run,a.output)
