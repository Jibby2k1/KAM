"""Draw full-space connectivity alongside matched null and PCA comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARMS=("dot","wider_lexical")
COLORS={"dot":"#177873","wider_lexical":"#667b91"}
LABELS={"dot":"Dot","wider_lexical":"Wider lexical"}
SEEDS=(220517,220531,220549)
STEPS=("0","256","1024")


def check(folder):
    rows={arm:[json.loads((folder/f"{s}-{arm}.json").read_text()) for s in SEEDS] for arm in ARMS}
    entries=[x for block in rows.values() for x in block]
    assert len({x["seal"] for x in entries})==len({x["protocol"] for x in entries})==1
    assert all(x["cohort"]==32 and x["points"]==256 for x in entries)
    for a,items in rows.items():
        assert [(r["seed"],r["arm"]) for r in items]==[(s,a) for s in SEEDS]
        assert all(r["thresholds"]==items[0]["thresholds"] for r in items)
    return rows


def summaries(rows):
    out={}
    for arm,records in rows.items():
        out[arm]={}
        for step in STEPS:
            out[arm][step]={}
            for kind in ("key","query"):
                d=[r["ages"][step][kind] for r in records]
                stats=[]
                for x in d:
                    err=np.asarray(x["sphere_spectrum_error_and_mean_shift"])
                    point=dict(full=x["full"]["spacing_ratio"],projected=x["projected"]["spacing_ratio"],
                        t90=x["full"]["t90"],median=x["full"]["median_merge"],
                        covariance_q95=float(np.quantile(x["gaussian_null_ratio"],.95)),
                        sphere_q95=float(np.quantile(x["spherical_null_ratio"],.95)),
                        mean_spectrum_error=float(err[:,0].mean()),
                        mean_resultant_shift=float(err[:,1].mean()))
                    point["above_both"]=point["full"]>max(point["sphere_q95"],point["covariance_q95"])
                    stats.append(point)
                out[arm][step][kind]=stats
    return dict(arms=out,final_key_gate=all(r["above_both"] for r in out["dot"]["1024"]["key"]))


def draw(rows,summary,out):
    colors={"0":"#94a6b3","256":"#b47136","1024":"#177873"}
    fig,axes=plt.subplots(1,3,figsize=(14.9,4.8),layout="constrained")
    for j,arm in enumerate(ARMS):
        ax=axes[j]
        sample=rows[arm]
        t=np.asarray(sample[0]["thresholds"])
        for step in STEPS:
            curves=np.asarray([r["ages"][step]["key"]["full"]["profile"] for r in sample])*100
            ax.plot(t,curves.mean(0),label=f"Step {step}",color=colors[step],linewidth=2)
            ax.fill_between(t,curves.min(0),curves.max(0),color=colors[step],alpha=.12)
        ax.set(title=f"{LABELS[arm]} keys · full 48 dimensions",xlabel="Distance threshold",
               ylabel="Largest connected component (%)",ylim=(0,102),xlim=(0,1.30))
        ax.set_xticks(np.arange(0.,1.31,.2))
        ax.legend(frameon=False,fontsize=9,loc="lower right")
    ax=axes[2]
    positions=np.arange(3)
    for j,arm in enumerate(ARMS):
        for i,step in enumerate(STEPS):
            r=summary["arms"][arm][step]["key"]
            offset=j*.20-.10
            ax.scatter([i+offset-.031,i+offset,i+offset+.031],[u["full"] for u in r],
                       color=COLORS[arm],s=31,zorder=4,label=LABELS[arm] if i==0 else None)
            ax.plot([i+offset-.06,i+offset+.06],[max(u["sphere_q95"] for u in r)]*2,
                    color=COLORS[arm],linewidth=1.3)
    ax.set(title="Late merge relative to typical spacing",xlabel="Optimizer step",ylabel="90% merge / median merge",
           xticks=positions,xticklabels=STEPS)
    ax.text(.025,.96,"Lines mark the largest sphere-null 95th percentile",
            transform=ax.transAxes,va="top",fontsize=8)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left",bbox_to_anchor=(0,.87),frameon=False,fontsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Learned key groups in the original search space",fontsize=18,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=check(a.receipts)
    report=summaries(rows)
    draw(rows,report,a.out)
    a.summary.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
