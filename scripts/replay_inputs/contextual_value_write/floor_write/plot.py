"""Show effect of a probability-floor correction at equal pointwise loss cap."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(data,out):
    choices=(("mix","Uniform mixture","#758a96"),("surplus","Surplus redistribution","#b18360"),
             ("projection","KL projection","#157783"))
    fig,axs=plt.subplots(1,2,figsize=(9.4,3.5),layout="constrained",sharey=True)
    for ax,(role,name) in zip(axs,(("validation","Opened web validation"),("fr","Opened Federal Register")),strict=True):
        s=data["panels"][role]["scores"]["all"]
        gap=s["base/nll"]-s["full/nll"]
        for j,(method,title,color) in enumerate(choices):
            vals=[100*(s["base/nll"]-s[f"{rank}/{method}/nll"])/gap for rank in ("pca","full")]
            ax.bar(np.arange(2)+(j-1)*.22,vals,.19,label=title,color=color)
        ax.set(title=name,xticks=(0,1),xticklabels=("Training PCA 48","Full frozen state"),ylim=(0,83))
        ax.spines[["top","right"]].set_visible(False)
    axs[0].set_ylabel("Full-context likelihood gap recovered (%)")
    axs[1].legend(frameon=False,fontsize=8,loc="upper left")
    fig.savefig(out,dpi=180,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("result",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.result.read_text()),a.out)
