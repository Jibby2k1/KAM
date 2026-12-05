"""Plot known audit quality and the effect of erasing uninformative audits."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


ARMS = (("scaled", "Scaled signed", "#00736d"), ("raw", "Raw signed", "#a86436"), ("gru", "Matched GRU", "#42688d"))
AGES = ("0", "32", "128", "320", "640")


def plot(d, out):
    paper, ink = "#fcfbf7", "#182738"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.4, "text.color": ink,
                         "axes.labelcolor": ink, "axes.facecolor": paper, "figure.facecolor": paper,
                         "savefig.facecolor": paper, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a,b) = plt.subplots(1,2,figsize=(12.1,5.0))
    fig.subplots_adjust(top=.735,bottom=.17,left=.09,right=.972,wspace=.38)
    fig.text(.07,.952,"Can the model ignore an uninformative audit?",va="top",weight="bold",fontsize=21)
    fig.text(.07,.869,"Each model sees the audit error rate. Five paired seeds on independent held revisions.",
             va="top",fontsize=10.4,color="#496370")
    x = np.arange(len(AGES))
    for name, label, color in ARMS:
        pts = [d["trajectory"][z][name] for z in AGES]
        seq = np.array([[p[k]["by_seed"] for k in ("0.15","0.3")] for p in pts]).mean(1)
        center = seq.mean(1)
        half = 2.7764451052 * seq.std(1, ddof=1) / 5**.5
        a.plot(x,center,"o-",c=color,label=label,lw=1.9,ms=4)
        a.fill_between(x,center-half,center+half,color=color,alpha=.12)
    a.legend(frameon=False,fontsize=8.8)
    a.set_xticks(x,AGES)
    a.set_xlabel("Optimizer updates")
    a.set_ylabel("Excess next-state loss (nats)")
    for j,(arm,label,c) in enumerate(ARMS):
        r = d["noisy_audit_erasure_delta"][arm]
        b.bar(j,100*r["mean"],width=.53,color=c,zorder=3)
        b.scatter(np.repeat(j,5)+np.linspace(-.085,.085,5),100*np.array(r["by_seed"]),
                  c=ink,alpha=.54,s=13,zorder=4)
    b.set_xticks(range(len(ARMS)),[x[1] for x in ARMS])
    b.set_ylabel("Absolute forecast change (percentage points)")
    a.set_title("Average at 15% and 30% held error", loc="left",pad=10,fontsize=11,weight="bold")
    b.set_title("Remove audits that carry no information", loc="left",pad=10,fontsize=11,weight="bold")
    for ax in (a,b):
        ax.grid(axis="y",alpha=.22)
    fig.savefig(out,dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(json.loads(a.summary.read_bytes()),a.output)
