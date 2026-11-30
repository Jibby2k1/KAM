#!/usr/bin/env python3
"""Draw the annotated QMSum ceiling as candidate depth rises."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PAGE = "#fbfaf7"
INK = "#1c2833"
MUTED = "#506576"
GRID = "#d8e3e8"
DENSE = "#176d68"
FUSION = "#456e89"
ORACLE = "#a45725"


def draw(source,target):
    data = json.loads(source.read_bytes())
    assert data["protocol"]=="kam-qmsum-annotated-shortlist-ceiling-v1" and data["queries"]==49
    figure,axis = plt.subplots(figsize=(9.6,4.65),facecolor=PAGE)
    axis.set_facecolor(PAGE)
    figure.subplots_adjust(left=.105,right=.955,bottom=.185,top=.73)
    figure.text(.105,.905,"Wider candidate pools expose more evidence",fontsize=18,color=INK,weight="bold")
    figure.text(.105,.835,"49 QMSum questions · 23 meetings · eight chunks in every reader prompt",
                fontsize=10,color=MUTED)
    axis.grid(axis="y",color=GRID,linewidth=.8)
    axis.set_axisbelow(True)
    axis.set_ylim(20,103)
    axis.set_xlim(6,53)
    axis.set_yticks([20,40,60,80,100],["20%","40%","60%","80%","100%"])
    axis.set_xticks([8,12,16,24,32,48])
    axis.set_ylabel("Least-covered span",color=INK,labelpad=9)
    axis.set_xlabel("Candidate pool size",color=INK,labelpad=9)
    axis.tick_params(axis="both",length=0,labelsize=9,colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for mode,color,label in (("frozen-e5",DENSE,"E5 shortlist"),("rrf",FUSION,"E5 + BM25 shortlist")):
        cell = data["shortlists"][mode]
        depth = sorted(map(int,cell))
        x = [100*cell[str(k)]["ceiling"]["mean"] for k in depth]
        axis.plot(depth,x,"o-",label=label,color=color,markersize=4.8,linewidth=2.0)
        if mode=="frozen-e5":
            low,high = ([100*cell[str(k)]["ceiling"]["ci95_document"][i] for k in depth] for i in (0,1))
            axis.fill_between(depth,low,high,color=color,alpha=.12,linewidth=0)
    full = 100*data["max_min_oracle"]["mean"]
    axis.axhline(full,linestyle=(0,(3,3)),color=ORACLE,linewidth=1.6)
    axis.text(32,full+3.2,f"Full transcript {full:.1f}%",color=ORACLE,fontsize=9)
    axis.legend(frameon=False,loc="lower right",labelcolor=INK,fontsize=9)
    figure.text(.105,.044,"The selector uses annotated spans to measure a ceiling. Shading shows the E5 95% meeting interval.",
                color=MUTED,fontsize=8.3)
    figure.savefig(target,dpi=160,facecolor=figure.get_facecolor())
    plt.close(figure)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    draw(args.summary,args.output)
