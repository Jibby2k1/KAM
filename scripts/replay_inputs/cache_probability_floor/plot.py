"""Summarize the guard tradeoff and the gap between pair preference and readout."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from signed import read

COLOR=dict(book="#315f94",crec="#aa4b37",wiki="#315f94")
NAME=dict(book="Gutenberg",crec="U.S. Senate",wiki="Wikipedia")


def draw(d,out):
    fig,axs=plt.subplots(1,3,figsize=(14.6,4),layout="constrained")
    stages=(("wiki",0),("wiki",1),("crec",0),("crec",1))
    for i,(role,shift) in enumerate(stages):
        r=d[f"opened/{role}/{shift}"]["guard"]["unverified"]["all"]
        for j,key in enumerate(("repair_over_original","repair_over_uniform")):
            v=r[key]; m=v["mean"]; lo,hi=v["ci"]
            axs[0].errorbar(m,i+.13*(2*j-1),xerr=[[m-lo],[hi-m]],fmt="so"[j],color=COLOR[role],
                             capsize=3,label=("vs raw proposal","vs uniform mix")[j] if i==0 else None)
    axs[0].set_yticks(range(4),["Wiki • native","Wiki • shifted","Senate • native","Senate • shifted"])
    axs[0].invert_yaxis()
    axs[0].axvline(0,color="#677a8a",lw=.8)
    axs[0].set(title="All-byte guard at 0.15 nats",xlabel="NLL saved (nats/byte)")
    axs[0].legend(frameon=False,fontsize=8)
    for j,role in enumerate(("book","crec")):
        for i,shift in enumerate((0,1,3)):
            row=d[f"fresh/{role}/{shift}"]["paired"]["source_over_unverified"]["nll"]["all"]
            m=row["mean"]; lo,hi=row["ci"]
            axs[1].errorbar(m,i+.13*(2*j-1),xerr=[[m-lo],[hi-m]],fmt="o",color=COLOR[role],capsize=3,
                            label=NAME[role] if i==0 else None)
        for j2,mode in enumerate(("query","source")):
            y=[]
            for i,shift in enumerate((1,3)):
                v=d[f"fresh/{role}/{shift}"]["pairs"][mode]["accuracy"]
                y.append(v["mean"]*100)
            axs[2].plot([0,1],y,("--","-")[j2]+"o",color=COLOR[role],ms=4,
                        label=f"{NAME[role]} {mode}")
    axs[1].set_yticks(range(3),["Native","+1 shift","+3 shift"])
    axs[1].invert_yaxis()
    axs[1].axvline(0,color="#677a8a",lw=.8)
    axs[1].set(title="Does verification improve the read?",xlabel="Source-aware NLL saved vs unverified")
    axs[1].legend(loc="upper right",frameon=False,fontsize=8)
    axs[2].set_xticks([0,1],["+1 shift","+3 shift"])
    axs[2].axhline(50,color="#677a8a",ls=":",lw=.8)
    axs[2].set(title="Does it favor the authentic value?",ylabel="Matched pair preference accuracy (%)")
    axs[2].legend(frameon=False,fontsize=8)
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.20)
        ax.set_axisbelow(True)
    fig.savefig(out,dpi=190)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(read(a.result)["cohorts"],a.out)
