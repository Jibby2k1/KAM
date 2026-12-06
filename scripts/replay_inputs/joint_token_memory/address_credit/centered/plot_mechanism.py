"""Show contributions from targets whose correct address was gained or lost."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ORDER=("baseline_only","centered_only","both","neither")
LABEL=("Lost correct address","New correct address","Both correct","Neither correct")


def draw(report,out):
    fig,(a,b)=plt.subplots(1,2,figsize=(11.9,4.4),layout="constrained")
    rows=[report["strata"][k] for k in ORDER]
    color=("#9b523c","#177b74","#576e84","#899ba9")
    v=np.arange(len(rows))
    a.barh(v,[r["fraction"]*100 for r in rows],color=color,height=.54)
    a.set(title="Which targets gain or lose a correct address",xlabel="Share of all targets (%)",
          yticks=v,yticklabels=LABEL,ylim=(3.62,-.65))
    for i,(r,c) in enumerate(zip(rows,color,strict=True)):
        label=r["loss"]
        lo,hi=label["source_seed_ci"]
        b.hlines(i,lo,hi,linewidth=1.5,color=c)
        b.scatter(label["contribution"],i,s=46,marker="o",color=c,zorder=3)
        b.scatter(r["fixed_gate_loss"]["contribution"],i,s=58,marker="x",color="#364c60",zorder=4)
    b.axvline(0,color="#64748b",linestyle="--",linewidth=1)
    b.scatter([],[],s=46,color="#364c60",label="Normal inference")
    b.scatter([],[],s=58,marker="x",color="#364c60",label="Original gate fixed")
    b.set(title="Contribution to loss after centering",xlabel="Change in NLL per target (nats/token)",
          yticks=v,yticklabels=LABEL,ylim=(3.62,-.65))
    b.legend(frameon=False,fontsize=9,loc="lower right")
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x",alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle("More correct addresses can still hurt language prediction",fontsize=18,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(json.loads(a.summary.read_text()),a.out)
