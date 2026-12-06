"""Show the frozen stronger-backbone comparison and additive loss contributions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG="#f7f8f4"
INK="#243a4b"
BLUE="#356b91"
TEAL="#177c70"
BROWN="#a45131"


def plot(path,out):
    report=json.loads(path.read_text())
    rows=[r["results"] for r in report["seeds"]]
    assert len(rows)==3 and report["targets"]==49152 and report["source"]=="archival-validation"
    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.6),facecolor=BG)
    fig.subplots_adjust(left=.09,right=.97,bottom=.26,top=.72,wspace=.19)
    fig.text(.06,.92,"Calibration on a stronger pretrained model",
             weight="bold",fontsize=19,color=INK)
    fig.text(.06,.84,"SmolLM2-1.7B · 49,152 archived validation targets · three paired seeds",
             fontsize=10,color=INK)
    for ax in (a,b):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce8e3")
        ax.axhline(0,color="#8aa2a2",lw=.8)
        ax.tick_params(labelsize=9)
    panels=(
        (a,"Gain over untouched short context",
         (("Lexical\nonly",BLUE,[r["references"]["native"]-r["references"]["lexical"] for r in rows]),
          ("Matched\nmixture",BROWN,[r["references"]["native"]-r["mixture"]["nll"] for r in rows]),
          ("Factorized",TEAL,[r["references"]["native"]-r["factorized"]["nll"] for r in rows]))),
        (b,"Factorized gain over matched mixture",
         (("Membership",BLUE,[r["mixture"]["membership"]-r["factorized"]["membership"] for r in rows]),
          ("Conditional",BROWN,[r["mixture"]["conditional"]-r["factorized"]["conditional"] for r in rows]),
          ("Total",TEAL,[r["mixture"]["nll"]-r["factorized"]["nll"] for r in rows]))),
    )
    for ax,title,measures in panels:
        for i,(_,color,vals) in enumerate(measures):
            y=1000*np.asarray(vals)
            ax.bar(i,y.mean(),width=.58,color=color,alpha=.72)
            ax.scatter(i+np.array([-.105,0,.105]),y,color=color,s=16,zorder=3)
        ax.set_xticks(range(3),labels=[x[0] for x in measures])
        ax.set_title(title,loc="left",weight="bold",fontsize=11,color=INK)
        ax.set_ylabel("NLL gain (millinats/token)",fontsize=9)
    a.set_ylim(0,1.87)
    b.set_ylim(-.62,.04)
    fig.savefig(out,dpi=154)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(a.receipt,a.output)
