"""Plot native recovery, the date intervention, and score components."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import read_scores, choose


def export_points(root, target):
    data=np.load(root/"test.npz")
    receipt=json.loads((root/"seal.json").read_text())
    w=np.array(receipt["weights"])
    scores,best,_,_=read_scores(data,w,"joint")
    pred=choose(scores,receipt["cutoffs"]["joint"])
    with target.open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["semantic_margin","temporal_margin","decision"])
        for j in np.flatnonzero(data["meta"][:,2]==0):
            truth=data["meta"][j,1]
            row=data["x"][j]
            delta=row[best[j,truth]]-row[best[j,1-truth]]
            score=float(delta[0]*w[0]+delta[3]*w[3])
            temporal=float(delta[1:3]@w[1:3])
            outcome="abstained" if pred[j]==2 else "correct" if pred[j]==truth else "wrong"
            writer.writerow([score,temporal,outcome])


def plot(result, points, figure):
    r=json.loads(result.read_text())
    fig,(left,middle,right)=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    names=["frozen_qa","year","joint","independent"]
    labels=["Frozen QA","Local years","Joint","Independent"]
    colors=["#577891","#B87745","#147D72","#7258A3"]
    for i,(arm,label,color) in enumerate(zip(names,labels,colors)):
        data=r["arms"][arm]
        native=data["native"]
        counts=[100*native[key]/native["pairs"] for key in ("both_correct","same_value_on_both_queries")]
        bars=left.bar(np.arange(2)+(i-1.5)*0.2,counts,0.19,label=label,color=color)
        left.bar_label(bars,fmt="%.0f",padding=2,fontsize=8)
        effect=data["matched_sham_minus_year_removal"]
        mean=100*effect["mean"]
        a,b=[100*v for v in effect["ci95"]]
        middle.errorbar(mean,i,xerr=[[mean-a],[b-mean]],color=color,marker="o",capsize=4)
    left.set_xticks(range(2),["Both dates correct","Same answer both dates"])
    left.set(ylabel="Percent of pairs",title="The question changes, the passage stays fixed",ylim=(0,112))
    left.legend(loc="upper center",ncols=2,fontsize=8,frameon=False)
    middle.axvline(0,color="#778492",lw=0.8)
    middle.set_yticks(range(4),labels)
    middle.set(xlabel="Correct-read change (percentage points)",title="Sham minus year removal")
    middle.invert_yaxis()
    items=list(csv.DictReader(points.open()))
    for choice,color in [("correct","#147D72"),("wrong","#BD644E"),("abstained","#8E98A4")]:
        xs=[float(x["semantic_margin"]) for x in items if x["decision"]==choice]
        ys=[float(x["temporal_margin"]) for x in items if x["decision"]==choice]
        right.scatter(xs,ys,s=14,c=color,alpha=0.6,label=choice.capitalize())
    extent=right.get_xlim()
    threshold=r["fit"]["cutoffs"]["joint"]
    if threshold is not None:
        xx=np.array(extent)
        right.plot(xx,-xx+threshold,ls="--",color="#747B88",lw=1)
        right.plot(xx,-xx-threshold,ls="--",color="#747B88",lw=1)
        right.set_xlim(extent)
        finite=np.array([float(x["temporal_margin"]) for x in items])
        right.set_ylim(finite.min()-0.4,finite.max()+0.4)
    right.axvline(0,color="#afb8c0",lw=0.75)
    right.axhline(0,color="#afb8c0",lw=0.75)
    right.set(xlabel="Semantic and position margin",ylabel="Local-year margin",
              title="Where time cues change the joint score")
    right.legend(frameon=False,fontsize=8)
    for ax in (left,middle,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=0.13)
        ax.set_axisbelow(True)
    fig.savefig(figure,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path)
    p.add_argument("points",type=Path)
    p.add_argument("figure",type=Path)
    p.add_argument("--export-from",type=Path)
    a=p.parse_args()
    if a.export_from:
        export_points(a.export_from,a.points)
    plot(a.result,a.points,a.figure)
