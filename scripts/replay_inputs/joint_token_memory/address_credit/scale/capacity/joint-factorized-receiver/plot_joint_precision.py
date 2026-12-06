"""Summarize native and FP32 top-k tie rates using the same projected features."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BANDS = ("near","far")
ARMS = ("factorized","mixture")
STEPS = ("0","2048")
WIDTHS = (192,288)
SEEDS = (220517,220531,220549)
METRICS = ("bf16_boundary_tie","fp32_boundary_tie","exact_bf16_fp32_agreement","slot_agreement")
INK = "#243a4b"
BG = "#f7f8f4"
COLORS = ("#a45131","#177c70")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def aggregate(root):
    code = sha(root/"trace_joint_precision.py")
    seal = sha(root/"JOINT_TRAIN_SEAL.json")
    results = []
    for w in WIDTHS:
        for s in SEEDS:
            p = root/"joint_precision"/f"{w}-{s}.json"
            row = json.loads(p.read_text())
            assert (row["width"],row["seed"],row["seal"],row["code"],row["windows"],row["source"]) == (
                w,s,seal,code,64,"archival-validation")
            for a in ARMS:
                for t in STEPS:
                    for b in BANDS:
                        d = row["results"][a][t][b]
                        assert set(d)==set(METRICS)
                        assert all(0<=v<=1 for v in d.values())
                        assert d["exact_bf16_fp32_agreement"]<=d["slot_agreement"]
            results.append(row)
    summary = {}
    for t in STEPS:
        summary[t] = {}
        for b in BANDS:
            data = {m:[row["results"][a][t][b][m] for row in results for a in ARMS] for m in METRICS}
            summary[t][b] = {m:dict(mean=float(np.mean(vals)),range=[min(vals),max(vals)])
                             for m, vals in data.items()}
    return dict(seal=seal,code=code,results=results,summary=summary)


def plot(data, out):
    fig, axes = plt.subplots(1,2,figsize=(11.2,4.85),facecolor=BG,sharey=True)
    fig.subplots_adjust(left=.09,right=.96,bottom=.27,top=.73,wspace=.20)
    fig.text(.06,.93,"Many shortlist ties come from score rounding",
             fontsize=18,weight="bold",color=INK)
    fig.text(.06,.85,"Same projected queries and keys · exact equality at the top-k cutoff",
             fontsize=10,color=INK)
    for ax, t in zip(axes,STEPS,strict=True):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dce8e3",lw=.8)
        ax.set_axisbelow(True)
        for i,(metric,label) in enumerate(zip(METRICS[:2],("Native BF16 scores","FP32 dot scores"))):
            for j,band in enumerate(BANDS):
                v = data["summary"][t][band][metric]
                x = j+(i-.5)*.28
                ax.bar(x,100*v["mean"],width=.24,color=COLORS[i],alpha=.77,label=label if j==0 else None)
                ax.vlines(x,*[100*q for q in v["range"]],color=INK,lw=1.1)
                ax.text(x,100*max(v["range"])+2.,f"{100*v['mean']:.1f}%",ha="center",fontsize=9,color=INK)
        ax.set_xticks((0,1),labels=("Nearby","Distant"))
        ax.set_title("Initialization" if t=="0" else "After 2,048 steps",loc="left",weight="bold",color=INK)
        ax.set_ylim(0,100)
    axes[0].set_ylabel("Queries with a boundary tie (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.52,.06),ncols=2,frameon=False)
    fig.savefig(out,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    result=aggregate(a.root)
    a.summary.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    plot(result,a.figure)
