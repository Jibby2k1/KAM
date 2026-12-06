"""Plot checkpoint dynamics, held gains, and stability of low-dimensional views."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CASES=("adaptive","query","identity","context","reconstruction")
COLORS=dict(zip(CASES,("#62645c","#5d5d95","#966e43","#0e7884","#a5466b")))
NAMES=dict(adaptive="Adaptive copy",query="Query only",identity="Token identity",
           context="Context state",reconstruction="+ Reconstruction")


def draw(result,temporal,fits,out):
    fig,axs=plt.subplots(2,3,figsize=(13.6,8),layout="constrained")
    a,b,c,d,e,f=axs.ravel()
    panels={"Fresh web":result["panels"]["fresh"],"Later issues":temporal["panel"]}
    for arm in CASES:
        runs=[row["arms"][arm]["trace"] for row in fits]
        ages=[x["age"] for x in runs[0]]
        values=np.asarray([[x["dev_nll"] for x in run] for run in runs])
        a.plot(ages,values.mean(0),".-",color=COLORS[arm],label=NAMES[arm])
        a.fill_between(ages,values.min(0),values.max(0),color=COLORS[arm],alpha=.11,linewidth=0)
    a.set(title="Validation likelihood during learning",xlabel="Optimizer updates",ylabel="NLL (nats per token)")
    a.legend(fontsize=8,frameon=False)

    row_labels=[]
    for j,(name,p) in enumerate(panels.items()):
        for off,stratum in enumerate(("all","miss")):
            y=2*j+off
            row_labels.append(name + (" · all" if off==0 else " · copy miss"))
            for mark,arm in ((-.12,"context"),(.12,"reconstruction")):
                m=p["gains"][f"{arm}/identity/{stratum}"]
                b.hlines(y+mark,*m["seed_and_group_ci"],color=COLORS[arm],alpha=.26,lw=5)
                b.hlines(y+mark,*m["ci"],color=COLORS[arm],lw=1.6)
                b.scatter(m["mean"],y+mark,color=COLORS[arm],s=18,
                          label=NAMES[arm] if y==0 else None)
    b.axvline(0,color="#555f65",lw=.8)
    b.axvline(.002,color="#8a9297",ls="--",lw=.8)
    b.set(title="Context state versus token identity",xlabel="NLL saved (nats per token)",
          yticks=range(4),yticklabels=row_labels,ylim=(3.5,-.5))
    b.legend(fontsize=8,frameon=False)

    for j,(name,p) in enumerate(panels.items()):
        for mark,arm in ((-.12,"context"),(.12,"reconstruction")):
            m=p["gains"][f"{arm}/earlier_donor/replaceable"]
            c.hlines(j+mark,*m["ci"],color=COLORS[arm],lw=1.6)
            c.scatter(m["mean"],j+mark,color=COLORS[arm],s=20)
    c.axvline(0,color="#555f65",lw=.8)
    c.set(title="Same-token earlier-donor intervention",xlabel="NLL increase (nats per target)",
          yticks=range(2),yticklabels=list(panels),ylim=(1.5,-.5))
    g=result["panels"]["fresh"]["geometry"]
    for axis,key,title in ((d,"pca","PCA view"),(e,"random","Fixed random view")):
        points=np.asarray(g["source"][key])
        axis.scatter(*points.T,s=10,color=COLORS["context"],alpha=.45)
        axis.set(title=f"{title} of the same source states",xlabel="Coordinate 1",ylabel="Coordinate 2")
    keys=("query","identity","source","sham","teacher")
    for j,key in enumerate(("pca","random")):
        f.barh(np.arange(len(keys))+(j-.5)*.3,[g[k]["distance_correlation"][key] for k in keys],
               height=.27,color=("#137785","#9d7974")[j],label=("PCA","Random")[j])
    f.set(title="How much geometry survives projection?",xlabel="Distance correlation with 48 dimensions",
          yticks=range(len(keys)),yticklabels=[k.capitalize() for k in keys],xlim=(-.15,1),ylim=(4.5,-.5))
    f.legend(fontsize=8,frameon=False)
    for axis in axs.ravel():
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("main","temporal","fit_dir","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    def load(path):
        return json.loads(path.read_text())

    draw(load(a.main),load(a.temporal),[load(f) for f in sorted(a.fit_dir.glob("*.json"))],a.out)
