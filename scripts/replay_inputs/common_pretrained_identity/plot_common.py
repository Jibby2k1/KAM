"""Visualize ordinary learning and true low-rank output-map geometry."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS=(881431,881449,881461)
AGES=(0,128,256,512,768,1024)
BLOCKS=(3,4,5)
BLUE="#245f89"
GREEN="#2b8168"
BROWN="#a75a45"


def draw(root,output):
    seals=[json.loads((root/f"seed-{s}/seal.json").read_text()) for s in SEEDS]
    results=json.loads((root/"summary.json").read_text())
    fig,(loss,geom,held)=plt.subplots(1,3,figsize=(14.9,4.5),layout="constrained")
    tokens=np.asarray(AGES)*512/1000
    for arm,label,color in (("retained","Retained objective",BLUE),("independent","Independent objective",GREEN),
                            ("plain","Local-only objective",BROWN)):
        values=np.array([[seal["arms"][arm]["checkpoints"][str(age)]["nll"]["retained"]
                          for age in AGES] for seal in seals])
        loss.plot(tokens,values.mean(0),color=color,label=label,marker="o",ms=3)
        loss.fill_between(tokens,values.min(0),values.max(0),color=color,alpha=.15)
    loss.set(title="Development under the same read",xlabel="Training targets (thousands)",ylabel="NLL (nats/subword)")
    loss.legend(fontsize=8)
    g=results["geometry_cross"]
    for block,color in zip(BLOCKS,(BLUE,GREEN,BROWN)):
        points=np.asarray([[g[str(s)][str(age)]["retained_independent"][str(block)]
                            for age in AGES[1:]] for s in SEEDS])
        geom.plot(tokens[1:],points.mean(0),color=color,marker="o",ms=3,label=f"Block {block}")
        geom.fill_between(tokens[1:],points.min(0),points.max(0),color=color,alpha=.14)
    geom.set(title="Retained vs. independent output maps",xlabel="Training targets (thousands)",
             ylabel="Cosine of effective adapter map")
    geom.legend(fontsize=8)
    labels=(("england","UK minutes"),("nonfiction","Nonfiction, pooled"),("vanloon","Van Loon"),("washington","Washington"))
    keys=(("train_and_read","Training + read",BLUE,"o"),("train_at_retained_read","Training only",GREEN,"s"),
          ("read_at_initial","Read only at initialization",BROWN,"^"))
    for i,(name,title) in enumerate(labels):
        for k,(field,label,color,marker) in enumerate(keys):
            v=results["panels"][name]["contrasts"][field]["all"]
            mean=v["gain"]*1000
            lo,hi=np.asarray(v["ci95"])*1000
            held.errorbar(mean,i+.22*(k-1),xerr=[[mean-lo],[hi-mean]],fmt=marker,
                          color=color,capsize=3,ms=4,label=label if i==0 else None)
    held.axvline(0,color="#555555",lw=.9)
    held.axvline(1,color="#777777",lw=.7,ls=":")
    held.set(title="Held contributions",xlabel="Loss reduction (millinats/subword)",
             yticks=np.arange(len(labels)),yticklabels=[label for _,label in labels])
    held.invert_yaxis()
    held.legend(fontsize=8,loc="best")
    for ax in (loss,geom,held):
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(output,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    draw(a.root,a.output)
