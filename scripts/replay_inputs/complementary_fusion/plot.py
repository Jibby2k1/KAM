"""Plot the fit, held effects and evidence use of a gated copy reader."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROLES=("web","temporal")
TITLES=("Web","Held issues")
ARMS=("dot","silu","product","wider_lexical","recency")
NAMES=dict(dot="Dot",silu="SiLU",product="Product",wider_lexical="Widened suffix",recency="Recency")
COLORS=dict(dot="#167a83",silu="#735b9c",product="#9a6e39",wider_lexical="#538259",recency="#697075")


def draw(r,fits,path):
    fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12.3,7.8),layout="constrained")
    for arm in ARMS:
        curves=[]
        for fit in fits:
            f=fit["arms"][arm]
            ages=[x["age"] for x in f["trace"]]
            curves.append([f["baseline"]-x["nll"] for x in f["trace"]])
        values=np.asarray(curves)
        a.plot(ages,values.mean(0),".-",label=NAMES[arm],color=COLORS[arm])
        a.fill_between(ages,values.min(0),values.max(0),color=COLORS[arm],alpha=.14,lw=0)
    a.axhline(0,color="#808a91",lw=.8)
    a.set(title="What changed during gate training?",xlabel="Optimizer updates",
          ylabel="NLL saved over adaptive copy (nats/token)")
    a.legend(frameon=False,fontsize=8)
    controls=("adaptive","dot/static","wider_lexical/learned")
    labels=("Adaptive copy","Constant dot","Widened suffix")
    for j,role in enumerate(ROLES):
        p=r["panels"][role]
        for i,(base,color) in enumerate(zip(controls,("#2d414c","#b67851","#558758"),strict=True)):
            y=j*4+i
            v=p["comparisons"][base]["all"]
            b.hlines(y,*v["seed_and_group_ci"],color=color,alpha=.25,lw=5)
            b.hlines(y,*v["ci"],color=color,lw=1.5)
            b.scatter(v["mean"],y,color=color,s=19)
    b.axvline(0,color="#58636a",lw=.8)
    b.axvline(.002,color="#8c979b",lw=.8,ls="--")
    b.set(title="Held dot fusion vs. controls",xlabel="NLL saved (nats per token)",
          yticks=(0,1,2,4,5,6),yticklabels=[f"{t} · {n}" for t in TITLES for n in labels],ylim=(6.55,-.55))
    support=("dot","silu","product","wider_lexical","recency")
    for j,(role,title) in enumerate(zip(ROLES,TITLES,strict=True)):
        p=r["panels"][role]
        q=np.array([p["geometry"][s]["hit"] for s in support])*100
        c.bar(np.arange(len(support))+(j-.5)*.34,q,width=.31,color=("#147a85","#c19270")[j],label=title)
        c.hlines(100*p["lex_hit"],-.48,len(support)-.52,color=("#147a85","#c19270")[j],lw=.95,ls="--")
    c.set(title="Does the correct token enter the bank?",ylabel="Candidate coverage (%)",
          xticks=range(len(support)),xticklabels=[NAMES[k] for k in support],ylim=(0,80))
    c.legend(frameon=False,fontsize=8)
    strata=("novel","lex_only","both","neither")
    names=("Geometry only","Lexical only","Both","Neither")
    for j,(role,title) in enumerate(zip(ROLES,TITLES,strict=True)):
        p=r["panels"][role]
        q=[100*p["mass"]["dot"][k] for k in strata]
        d.bar(np.arange(len(strata))+(j-.5)*.34,q,width=.31,color=("#147a85","#c19270")[j],label=title)
    d.set(title="What weight does the gate give geometry?",ylabel="Mean blend weight (%)",
          xticks=range(len(strata)),xticklabels=names)
    d.legend(frameon=False,fontsize=8)
    for x in (a,b,c,d):
        x.spines[["top","right"]].set_visible(False)
    fig.savefig(path,dpi=180,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("plot",type=Path)
    a=p.parse_args()
    def read(path):
        return json.loads(path.read_text())
    draw(read(a.receipts/"result.json"),[read(x) for x in sorted((a.receipts/"fits").glob("*.json"))],a.plot)
