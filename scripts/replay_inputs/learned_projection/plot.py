"""Parallel learning and transfer panels for prediction of missing context."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

ARMS=("query","identity","mean","ordered")
NAMES=dict(query="Query only",identity="Token identity",mean="Mean context",ordered="Time-ordered context")
COLORS=dict(query="#6767a0",identity="#b17c57",mean="#8f658a",ordered="#127686")
ROLES=("web","temporal")
TITLES=("Fresh web","Later issues")


def draw(data,fits,out):
    fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12.2,7.5),layout="constrained")
    pca=[fit["arms"] for fit in fits if fit["basis"]=="pca"]
    for k in ARMS:
        traces=[[row for row in seed[k]["traces"] if int(row["name"])<=1024] for seed in pca]
        ages=[int(row["name"]) for row in traces[0]]
        points=np.array([[r["skill"] for r in rows] for rows in traces])
        a.fill_between(ages,points.min(0),points.max(0),color=COLORS[k],alpha=.16,linewidth=0)
        a.plot(ages,points.mean(0),".-",label=NAMES[k],color=COLORS[k])
    a.set(title="Validation state reconstruction",xlabel="Optimizer updates",
          ylabel="Squared error reduction vs. zero")
    a.legend(frameon=False,fontsize=8,loc="lower right")
    for j,(role,title) in enumerate(zip(ROLES,TITLES,strict=True)):
        p=data[role]["panel"]
        for off,(arm,label,col) in enumerate((("adaptive","Adaptive copy","#323e46"),("identity","Token identity",COLORS["identity"]),
                                              ("query","Query only",COLORS["query"]))):
            y=j*4+off
            v=p["delta"][arm]["all"]
            b.hlines(y,*v["seed_and_group_ci"],color=col,alpha=.26,lw=5)
            b.hlines(y,*v["ci"],color=col,lw=1.6)
            b.scatter(v["mean"],y,color=col,s=19)
    b.axvline(0,color="#555f65",lw=.8)
    b.axvline(.002,color="#839199",lw=.8,ls="--")
    b.set(title="Ordered context versus controls",xlabel="NLL saved (nats per token)",
          yticks=(0,1,2,4,5,6),yticklabels=[f"{t} · {k}" for t in TITLES for k in ("copy","identity","query")],
          ylim=(6.5,-.5))

    for j,(role,title) in enumerate(zip(ROLES,TITLES,strict=True)):
        p=data[role]["panel"]
        for off,(arm,label,col) in enumerate((("local","vs. cropped, copy miss","#62695f"),
                ("same_token","earlier same-token donor","#147a84"),("reverse","reverse time order","#96608b"))):
            v=p["delta"][arm]["miss" if arm=="local" else "replaceable" if arm=="same_token" else "all"]
            y=j*4+off
            c.hlines(y,*v["ci"],color=col,lw=1.6)
            c.scatter(v["mean"],y,color=col,s=19)
    c.axvline(0,color="#555f65",lw=.8)
    c.set(title="Copy misses and interventions",xlabel="NLL difference (millionths of a nat per token)",
          yticks=(0,1,2,4,5,6),yticklabels=[f"{t} · {k}" for t in TITLES for k in ("miss vs. local","donor swap","reverse")],
          ylim=(6.5,-.5))

    c.xaxis.set_major_locator(MaxNLocator(5))
    c.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x*1e6:.0f}"))

    for j,(role,title) in enumerate(zip(ROLES,TITLES,strict=True)):
        geom=data[role]["panel"]["teacher_geometry"]
        for off,arm in enumerate(ARMS):
            readings=[seed[f"pca/nonlinear/{arm}"]["cosine"] for seed in geom.values()]
            xx=4.6*j+off
            d.scatter(np.full(len(readings),xx)+np.linspace(-.13,.13,len(readings)),readings,
                      color=COLORS[arm],s=18,label=NAMES[arm] if j==0 else None)
    d.set(title="Teacher alignment in 48 dimensions",ylabel="Cosine of predicted and teacher states",
          xticks=(1.5,6.1),xticklabels=TITLES)
    d.legend(frameon=False,fontsize=8,loc="best")
    for axis in (a,b,c,d):
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(out,dpi=185,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("receipts","out"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    def read(path):
        return json.loads(path.read_text())
    draw({r:read(args.receipts/f"{r}-result.json") for r in ROLES},
         [read(p) for p in sorted((args.receipts/"fits").glob("*.json"))],args.out)
