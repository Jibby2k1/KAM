"""Show ordinary gain, supported gain, and the inferred state occupancy."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BOOKS=("wilde","stoker","dana")
COLORS=("#2B6392","#2B866E","#AC6748")
ROWS=(("retained_over_baseline","Fresh read","o"),
      ("retained_over_independent","Independent, fitted","s"),
      ("retained_over_matched_gate","Independent, same gate","D"),
      ("retained_over_constant","Fixed retention gate","^"))


def render(root,path):
    results=json.loads((root/"summary.json").read_text())
    summary=results["domains"]
    fig,(left,mid,right)=plt.subplots(1,3,figsize=(14.8,4.5),layout="constrained")
    for ax,panel,title in ((left,"all","All ordinary subwords"),(mid,"supported_previous","Prior token matched a record")):
        for i,(name,ref,mark) in enumerate(ROWS):
            for j,(book,color) in enumerate(zip(BOOKS,COLORS)):
                point=summary[book]["panels"][panel]["contrasts"][name]
                gain=point["gain"]*1000
                lo,hi=np.asarray(point["ci95"])*1000
                ax.errorbar(gain,3-i+(j-1)*.18,xerr=[[max(0,gain-lo)],[max(0,hi-gain)]],marker=mark,
                            color=color,capsize=2.5)
        ax.axvline(0,color="0.5",lw=.9)
        ax.set(title=title,xlabel="Retained-record gain (millinats/subword)",
               yticks=range(4),yticklabels=[ref for _,ref,_ in reversed(ROWS)])
    mid.set_yticklabels([])
    left.legend(handles=[Line2D([0],[0],color=c,marker="o",linestyle="none",label=n.capitalize())
                         for n,c in zip(BOOKS,COLORS)],loc="best",fontsize=8,frameon=False)

    for i,(book,color) in enumerate(zip(BOOKS,COLORS)):
        state=summary[book]["state"]
        low,med,high=np.asarray(state["posterior_quantiles_when_active"])*100
        right.errorbar(med,2-i,xerr=[[med-low],[high-med]],marker="o",color=color,capsize=3)
    right.set(title="Cache trust after a supported token",xlabel="Posterior cache probability (%)",
              yticks=range(3),yticklabels=[x.capitalize() for x in reversed(BOOKS)],ylim=(-.7,2.7))
    right.text(.02,.06,"Median and 10th–90th percentiles",transform=right.transAxes,fontsize=8)
    for ax in (left,mid,right):
        ax.grid(alpha=.17)
        ax.set_axisbelow(True)
    fig.savefig(path,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    render(a.root,a.out)
