"""Draw paired membership agreement and its contribution to the perturbation loss."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from signed import read


def draw(data,out):
    fig,axs=plt.subplots(1,2,figsize=(9.3,3.55),layout="constrained")
    items=("both_hit","lost_hit","gained_hit","neither")
    labels=("Answer in both","Answer lost","Answer gained","Answer in neither")
    y=np.arange(4)
    for role,name,color,dy in (("wiki","Wikipedia","#335c91",-.15),
                               ("crec","U.S. Senate","#b15838",.15)):
        rows=[data[role]["categories"][i] for i in items]
        axs[0].barh(y+dy,[100*d["share"] for d in rows],height=.26,color=color,label=name)
        x=np.array([d["contribution"] for d in rows])
        lo,hi=np.array([d["contribution_ci"] for d in rows]).T
        axs[1].errorbar(x,y+dy,xerr=[x-lo,hi-x],fmt="o",ms=4,capsize=3,color=color,label=name)
    for ax in axs:
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x",alpha=.20)
        ax.set_axisbelow(True)
    axs[0].set(title="After shifting distant outputs",xlabel="Share of targets (%)")
    axs[0].legend(frameon=False,fontsize=8)
    axs[1].axvline(0,color="#667587",lw=.8)
    axs[1].set(title="Where the added loss comes from",xlabel="Contribution (nats per evaluated byte)")
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(read(a.report)["results"],a.out)
