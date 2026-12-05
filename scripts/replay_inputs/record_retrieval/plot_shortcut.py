"""Plot route categories and the balanced-payload intervention seed by seed."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report import SEEDS, read


def draw(root,dest):
    r=read(root,"balance-characterization.safe.json")
    fig,(address,payload)=plt.subplots(1,2,figsize=(11.1,4.8),layout="constrained")
    colors=("#b4c0d0","#ca7733","#915dad","#2d7a68")
    kinds=r["route_categories"]
    colors_by_seed=("#2d7a68","#915dad","#ca7733")
    coords=range(len(SEEDS))
    left=np.zeros(len(SEEDS))
    for i,category in enumerate(kinds):
        prob=np.array([r["seeds"][seed]["product_answer"]["score"]["balanced"]["route_mass"][i]
                      for seed in SEEDS])*100
        address.barh(coords,prob,left=left,color=colors[i],label=category,height=.48)
        left+=prob
    address.set(title="Where the answer-only product score reads",
                yticks=coords,yticklabels=[f"Seed {i+1}" for i in coords],xlabel="Attention mass (%)",xlim=(0,100))
    address.invert_yaxis()
    address.legend(ncols=2,fontsize=8,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.18))
    labels=("Checkerboard","All balanced","Unbalanced","Uniform")
    for i,seed in enumerate(SEEDS):
        held=read(root,f"held-{seed}.safe.json.gz")["arms"]["product_answer"]["4096"]["eval"]["64"]
        conditions=read(root,f"balance-{seed}.safe.json")["arms"]["product_answer"]["4096"]["eval"]
        metrics=[held["both_correct"]]+[conditions[key]["both_correct"]
                                        for key in ("balanced","unbalanced","uniform")]
        payload.plot(range(4),np.array(metrics)*100,label=f"Seed {i+1}",color=colors_by_seed[i],
                     marker=("o","s","^")[i],ms=5,lw=2,ls=("-","-","--")[i])
    payload.set(title="The same reader under new label assignments",xticks=range(4),xticklabels=labels,
                ylabel="Both complementary answers correct (%)",ylim=(-3,105))
    payload.legend(ncols=3,frameon=False,fontsize=8,loc="lower left")
    for ax in (address,payload):
        ax.title.set_fontweight("bold")
        ax.title.set_color("#182842")
        ax.spines[["top","right"]].set_visible(False)
    payload.grid(axis="y",alpha=.16)
    payload.set_axisbelow(True)
    fig.suptitle("Perfect checkerboard scores can hide a wrong lookup",fontsize=20,
                 fontweight="bold",color="#182842")
    fig.savefig(dest,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    draw(a.receipts,a.figure)
