"""Draw matched loss trajectories, state adaptation and held causal contrasts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS=("plain","fresh","independent","retained")
LABELS={"plain":"Local decoder","fresh":"Fresh cache","independent":"Independent records","retained":"Retained record"}
COLORS={"plain":"#746f74","fresh":"#aa644a","independent":"#2b856e","retained":"#2b6392"}
SEEDS=(881431,881449,881461)


def plot(root, output):
    seals=[json.loads((root/f"seed-{seed}/seal.json").read_text()) for seed in SEEDS]
    results=json.loads((root/"summary.json").read_text())["domains"]
    fig, (loss, gate, effects) = plt.subplots(1,3,figsize=(14.8,4.6),layout="constrained")
    for arm in ARMS:
        paths=[d["arms"][arm]["trace"] for d in seals]
        seen=np.asarray([p["step"] for p in paths[0]])*1024/1e6
        points=np.array([[p["nll"] for p in path] for path in paths])
        loss.plot(seen,points.mean(0),label=LABELS[arm],marker="o",ms=3,color=COLORS[arm])
        loss.fill_between(seen,points.min(0),points.max(0),color=COLORS[arm],alpha=.15)
        if arm in ("independent","retained"):
            posterior=100*np.array([[p["mean_gate"] for p in path] for path in paths])
            gate.plot(seen,posterior.mean(0),marker="o",ms=3,color=COLORS[arm])
            gate.fill_between(seen,posterior.min(0),posterior.max(0),color=COLORS[arm],alpha=.15)
    loss.set(title="Development likelihood",xlabel="Training targets (millions)",ylabel="NLL (nats/subword)")
    loss.legend(loc="upper right",fontsize=8)
    gate.set(title="Use of the extra memory state",xlabel="Training targets (millions)",ylabel="Mean extra mixture weight (%)")
    rows=(("2022","2022 minutes"),("2023","2023 minutes"),("books","Books, pooled"),
          ("jerome","Jerome"),("collins","Collins"),("gaskell","Gaskell"))
    for i,(name,title) in enumerate(rows):
        d=results[name]["contrasts"]
        for key,y,mark,color,label in (("identity_over_independent",i-.14,"o","#2b6392","Matched training"),
                                       ("frozen_identity",i+.14,"s","#aa644a","Frozen identity removal")):
            stat=d[key]["all"]
            value=stat["gain"]*1000
            lo,hi=np.asarray(stat["ci95"])*1000
            effects.scatter(np.asarray(stat["by_seed"])*1000,[y]*3,s=10,color=color,alpha=.55,zorder=4)
            effects.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt=mark,color=color,
                             capsize=3,ms=4,label=label if i==0 else None)
    effects.axvline(0,color="#535353",lw=.8)
    effects.set(title="Evidence for keeping record identity",xlabel="Loss reduction (millinats/subword)",
                yticks=np.arange(len(rows)),yticklabels=[title for _,title in rows])
    effects.invert_yaxis()
    effects.legend(loc="best",fontsize=8)
    for axis in (loss,gate,effects):
        axis.grid(alpha=.18)
        axis.set_axisbelow(True)
    fig.savefig(output,dpi=175,facecolor="white")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(args.root,args.output)
