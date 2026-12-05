"""Render the held geometry, verified merge trade-off and semantic stress test."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("root",type=Path)
p.add_argument("output",type=Path)
a=p.parse_args()
h=json.loads((a.root/"held.json").read_text())
d=json.loads((a.root/"dev-seal.json").read_text())
stress=json.loads((a.root/"paws.json").read_text())
r=h["results"]
paws=stress["stress"]["all"]
cols=["#62657b","#b46b42","#1b7282","#62558d","#477e63"]
models=["flat","lexical","learned","connected","oracle"]
labels=["Flat","Edit similarity","Learned complete link","Learned single link","Origin oracle"]
fig,axes=plt.subplots(2,2,figsize=(11.7,7.2),layout="constrained")
fig.suptitle("Near-copy grouping recovers more copies and merges more distinct reports",
             x=.014,ha="left",weight="bold")

ax=axes[0,0]
x=np.asarray(r["geometry"])
ax.scatter(x[:,0],x[:,1],color=cols[2],label="Same report",alpha=.68,s=16)
ax.scatter(x[:,2],x[:,3],color=cols[1],label="Different reports",alpha=.60,s=16)
ax.axhline(d["cuts"]["silu"],color=".3",ls="--",lw=1,label="Frozen learned cutoff")
ax.set(title="What the trained link score sees",xlabel="Character 4-shingle Dice overlap",
       ylabel="Learned link score")
ax.legend(frameon=False,fontsize=8,loc="lower right")

ax=axes[0,1]
for i,(m,color) in enumerate(zip(models,cols,strict=True)):
    ax.scatter([r["conditions"][w][m]["loss"] for w in ("repeated","distinct")],
               np.arange(2)+(i-2)*.074,label=labels[i],color=color,s=35)
ax.set(yticks=[0,1],yticklabels=["Near-copy added","Distinct record added"],
       title="Held source-matching log loss",xlabel="Nats per panel · lower is better")
ax.margins(y=.30)
ax.invert_yaxis()
ax.legend(frameon=False,fontsize=7,loc="best")

ax=axes[1,0]
i=np.arange(len(models))
ax.bar(i-.18,[100*r["conditions"]["repeated"][m]["missed_true"] for m in models],.36,
       label="Near-copies missed",color="#314f75")
ax.bar(i+.18,[100*r["conditions"]["distinct"][m]["false_merge"] for m in models],.36,
       label="Distinct-source panels falsely merged",color="#b46b42")
ax.set(xticks=i,xticklabels=["Flat","Edit","Complete","Single","Oracle"],
       title="Errors behind the same read",ylabel="Share of held panels (%)")
ax.legend(frameon=False,fontsize=8)

ax=axes[1,1]
stress_names=("exact","lex-3","linear","silu")
rates=[100*paws[k]["false_merge_rate"] for k in stress_names]
ax.bar(["Exact text","Edit similarity","Linear","SiLU"],rates,color=[cols[0],cols[1],cols[3],cols[2]])
for x,val in enumerate(rates):
    ax.text(x,val+1.7,f"{val:.1f}%",ha="center",fontsize=9)
ax.set(title="Frozen cutoffs on PAWS non-paraphrases",ylabel="Non-paraphrases falsely linked (%)",ylim=(0,104))
for ax in axes.flat:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=.17)
fig.savefig(a.output,dpi=190,facecolor="white")
