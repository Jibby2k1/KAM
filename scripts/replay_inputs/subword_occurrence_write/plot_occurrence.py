"""Show optimization, held contrasts, and answer-aware opportunity on separate axes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SEEDS=(881431,881449,881461)
DOMAINS=("darwin","dickens","doyle")
COLORS=("#27577F","#21836A","#AE6849")


def plot(root,path):
    f=[json.loads((root/f"fit-{seed}.json").read_text()) for seed in SEEDS]
    s=json.loads((root/"summary.json").read_text())["domains"]
    fig,(left,mid,right)=plt.subplots(1,3,figsize=(13.7,4.2),layout="constrained")
    for arm,label,c in (("static","Token-type prototype","#27577F"),("occurrence","Occurrence context","#AE6849")):
        histories=np.array([[z["dev_loss"] for z in e["arms"][arm]["history"]] for e in f])
        curves=(histories[:,:1]-histories)*1000
        x=np.arange(curves.shape[1])
        left.plot(x,curves.mean(axis=0),c=c,label=label,linewidth=1.8)
        left.fill_between(x,curves.min(axis=0),curves.max(axis=0),color=c,alpha=.18)
    left.axhline(0,color=".55",lw=1)
    left.set(title="Development checkpoint selection",xlabel="Training passes",
             ylabel="Gain over fixed clause read\n(millinats per subword)")
    left.legend(frameon=False,fontsize=8,loc="lower left")

    for col,(domain,c) in enumerate(zip(DOMAINS,COLORS)):
        for j,(metric,mark) in enumerate((("clause_over_lexical","o"),("occurrence_over_clause","s"),
                                          ("occurrence_over_static","^"))):
            z=s[domain]["all"]["contrasts"][metric]
            gain=1000*z["gain"]
            lo,hi=np.asarray(z["ci95"])*1000
            mid.errorbar(gain,2-j+(col-1)*.18,xerr=[[max(gain-lo,0)],[max(hi-gain,0)]],
                         color=c,marker=mark,capsize=2.5)
    mid.axvline(0,color=".5",lw=1)
    mid.set(title="Held natural subword prediction",xlabel="Gain (millinats per subword)",
            yticks=(0,1,2),yticklabels=("Occurrence vs prototype","Occurrence vs clause","Fixed clause vs lexical"))
    mid.legend(handles=[Line2D([0],[0],marker="o",color=c,linestyle="none",label=a.capitalize())
                        for a,c in zip(DOMAINS,COLORS)],loc="center right",fontsize=8,frameon=False)

    xp=np.arange(3)
    full=[s[n]["all"]["contrasts"]["oracle_over_clause"]["gain"] for n in DOMAINS]
    amb=[s[n]["ambiguous"]["contrasts"]["oracle_over_clause"]["gain"] for n in DOMAINS]
    right.bar(xp-.16,full,width=.29,color="#587FA2",label="All tokens")
    right.bar(xp+.16,amb,width=.29,color="#875455",label="Ambiguous subset")
    right.set(title="Hindsight read using the same records",xlabel="Held work",
              ylabel="Oracle gain (nats per subword)",xticks=xp,xticklabels=[a.capitalize() for a in DOMAINS])
    right.legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2)
    for ax in (left,mid,right):
        ax.grid(alpha=.14)
        ax.set_axisbelow(True)
    fig.savefig(path,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(a.root,a.output)
