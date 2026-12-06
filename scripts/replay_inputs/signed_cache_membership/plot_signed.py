"""Plot empirical likelihood and pointwise cost under membership budgets."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from signed import CAPS,key,read

C={"wiki":"#335c91","crec":"#b15838"}
NAME={"wiki":"Wikipedia","crec":"U.S. Senate"}


def draw(panel,out):
    fig,axs=plt.subplots(1,3,figsize=(14.2,4.15),layout="constrained")
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.22)
        ax.set_axisbelow(True)
    for source in ("wiki","crec"):
        for condition,style in (("clean","-"),("shift","--")):
            p=panel[f"{source}-{condition}"]
            series=[p["comparisons"][f"affine/{key(x)}_over_preserve"]["nll"]["all"] for x in CAPS]
            means=np.array([y["mean"] for y in series])
            limits=np.array([y["doc_ci"] for y in series])
            label=NAME[source]+(" shifted" if condition=="shift" else "")
            axs[0].plot(range(len(CAPS)),means,style+"o",ms=3,color=C[source],label=label)
            if condition=="clean":
                axs[0].fill_between(range(len(CAPS)),limits[:,0],limits[:,1],color=C[source],alpha=.14)
            realized=[p["scores"][f"affine/{key(x)}"]["worst_miss"] for x in CAPS[:-1]]
            axs[1].plot(CAPS[:-1],realized,style+"o",ms=3,color=C[source],label=label)
        p=panel[f"{source}-clean"]["scores"]
        for method,style,suffix in (("base","--","count prior"),("affine/0.15","-","signed, capped")):
            bins=p[method]["bins"]
            n=np.asarray(bins["n"])
            keep=n>=100
            axs[2].plot(np.asarray(bins["prob"])[keep]/n[keep],np.asarray(bins["hit"])[keep]/n[keep],
                        style+"o",ms=3,color=C[source],label=f"{NAME[source]} {suffix}")
    axs[0].axhline(0,color="#667587",lw=.8)
    axs[0].set_xticks(range(len(CAPS)),["0",".05",".15",".40","Uncapped"])
    axs[0].set(title="Benefit over exact fallback",xlabel="Miss-loss budget (nats)",ylabel="NLL saved (nats/byte)")
    axs[0].legend(frameon=False,fontsize=8)
    axs[1].plot([0,.4],[0,.4],":",color="#667587",label="Certified maximum")
    axs[1].set(title="Observed worst individual miss",xlabel="Miss-loss budget (nats)",ylabel="Highest additional NLL (nats)")
    axs[1].legend(frameon=False,fontsize=8)
    axs[2].plot([0,1],[0,1],":",color="#667587")
    axs[2].set(xlim=(0,1),ylim=(0,1),title="Does the cache contain the answer?",
               xlabel="Predicted probability",ylabel="Observed frequency")
    axs[2].legend(frameon=False,fontsize=7)
    fig.savefig(out,dpi=190)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(read(a.result)["panels"],a.out)
