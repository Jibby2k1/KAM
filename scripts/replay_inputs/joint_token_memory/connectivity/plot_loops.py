"""Show matched one-cycle persistence, null controls and one worked barcode."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARMS=("dot","wider_lexical")
STEPS=("0","256","1024")
SEEDS=(220517,220531,220549)
STYLE={"dot":("Dot","#167b76"),"wider_lexical":("Wider lexical","#6c8095")}


def collect(path):
    data={a:[json.loads((path/f"{s}-{a}.json").read_text()) for s in SEEDS] for a in ARMS}
    items=[r for x in data.values() for r in x]
    assert len({r["seal"] for r in items})==len({r["protocol"] for r in items})==1
    assert all(r["hosts"]==32 and len(r["samples"])==2 for r in items)
    summary={}
    for arm,records in data.items():
        assert [(r["arm"],r["seed"]) for r in records]==[(arm,s) for s in SEEDS]
        summary[arm]={}
        for t in STEPS:
            summary[arm][t]={}
            for k in ("query","key"):
                table=[]
                for r in records:
                    for j,u in enumerate(r["steps"][t][k]):
                        q=np.asarray(u["null"])
                        assert q.shape==(15,4)
                        marginal=np.quantile(q,.95,axis=0)
                        f=u["full"]["max_normalized"]
                        table.append(dict(seed=r["seed"],sample=j,full=f,pca=u["pca"]["max_normalized"],
                             covariance_q95=float(marginal[0]),sphere_q95=float(marginal[1]),
                             mean_null_spectrum_error=float(q[:,2].mean()),
                             passes=bool(f>max(marginal[:2]))))
                summary[arm][t][k]=table
    initial=[summary[a]["0"] for a in ARMS]
    assert initial[0]==initial[1]
    decision=all(z["passes"] for z in summary["dot"]["1024"]["query"])
    return data,dict(arms=summary,stable_dot_query_loop=decision)


def make_figure(raw,summary,out):
    fig,axes=plt.subplots(1,3,figsize=(13.8,4.65),layout="constrained")
    for k,ax in zip(("query","key"),axes[:2],strict=True):
        for i,a in enumerate(ARMS):
            name,color=STYLE[a]
            for idx,t in enumerate(STEPS):
                d=summary["arms"][a][t][k]
                offset=.25*i-.125
                x=idx+offset+np.linspace(-.06,.06,len(d))
                delta=[v["full"]-max(v["covariance_q95"],v["sphere_q95"]) for v in d]
                ax.scatter(x,delta,marker="o" if i==0 else "s",color=color,s=37,label=name if idx==0 else None)
        ax.axhline(0,color="#637485",linestyle="--",linewidth=1)
        plural="queries" if k=="query" else "keys"
        ax.set(title=f"Full-space {plural} against nulls",xlabel="Optimizer step",ylabel="Longest loop minus larger null cutoff",
               xticks=range(3),xticklabels=STEPS)
    axes[0].legend(frameon=False,fontsize=9)
    # Highest full-space lifetime by specification for illustration only.
    record=max((r["steps"]["1024"]["query"][i] for r in raw["dot"] for i in range(2)),
               key=lambda v:v["full"]["max_normalized"])
    ax=axes[2]
    for view,color,shift in (("full","#177b76",0),("pca","#ad6841",8)):
        u=record[view]
        for point,(a,b) in enumerate(u["intervals"][:6]):
            ax.plot([a/u["median"],b/u["median"]],[point+shift]*2,color=color,linewidth=2.4)
    ax.set(title="Example with the longest observed loop",xlabel="Distance / median pair distance",
           yticks=(2.5,10.5),yticklabels=("48D","2D PCA"),ylim=(13.3,-1))
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("The loop evidence varies across seeds and sampled positions",fontsize=18,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    rows,report=collect(a.receipts)
    make_figure(rows,report,a.out)
    a.summary.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
