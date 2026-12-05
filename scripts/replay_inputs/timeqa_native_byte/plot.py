"""Visualize the matched training, final language loss, and date-dose checks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(result,count,doses,figure):
    r=json.loads(result.read_text())
    c=json.loads(count.read_text())
    d=json.loads(doses.read_text())
    fig,(learn,held,check)=plt.subplots(1,3,figsize=(13.2,4.4),layout="constrained")
    colors=["#148071","#6558A4","#BB6D42"]
    for i,run in enumerate(r["seed_runs"]):
        history=run["checkpoints"]
        steps=sorted(map(int,history))
        learn.plot(steps,[history[str(s)]["dev_plain_nll"] for s in steps],
                   marker="o",color=colors[i],label=str(run["seed"]))
    learn.set(xlabel="Training step",ylabel="Development nats per byte",
              title="Next-byte learning on native text")
    learn.legend(title="Seed",frameon=False,fontsize=7)
    all_held=r["panels"]["all"]["nll"]
    vals=[all_held[arm] for arm in ("base","blind","dated")]
    vals.append(float(np.mean([arm["all_nll"] for arm in c.values()])))
    bars=held.bar(np.arange(4),vals,color=["#6F8797","#148071","#6558A4","#BD784A"])
    held.bar_label(bars,fmt="%.3f",fontsize=8,padding=2)
    held.set_xticks(range(4),["Decoder","Lexical\ncache","Date\ncache","5-byte\ncounts"])
    held.set(ylabel="Held nats per byte",ylim=(0,3),title="Simple counts lead")
    panel=d["conflict"]
    fit=r["panels"]["conflicting_date"]["contrasts"]["blind_to_dated"]
    results=[("Fitted date cache",fit),("Double matching mass",panel["boost_log2"]),
             ("Double shuffled mass",panel["sham_log2"]),("Label-aware dose",panel["oracle_direction"])]
    for i,(_,rec) in enumerate(results):
        mean=rec["gain"]
        lo,hi=rec["ci95"]
        check.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt="o",capsize=3,
                       color="#BD784A" if i==3 else "#137B70")
    check.axvline(0,color="#7A858F",lw=.8)
    check.set_yticks(range(len(results)),[key for key,_ in results])
    check.invert_yaxis()
    check.set(xlabel="Gain (nats per byte)",title="Where dates conflict")
    for ax in (learn,held,check):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(figure,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path);p.add_argument("counts",type=Path)
    p.add_argument("doses",type=Path);p.add_argument("figure",type=Path)
    a=p.parse_args()
    main(a.summary,a.counts,a.doses,a.figure)
