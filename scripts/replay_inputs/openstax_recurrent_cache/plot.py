"""Show cross-book language loss, causal controls, and a dev gate trajectory."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(result,trace,refit,figure):
    r=json.loads(result.read_text())
    t=json.loads(trace.read_text())
    sensitivity=json.loads(refit.read_text())["paired_refit"]
    fig,(left,center,right)=plt.subplots(1,3,figsize=(14,4.45),layout="constrained")
    books=("test_government","test_history")
    labels=("Government","U.S. History")
    arms=("decoder","count","count_short","count_long","recurrent")
    colors=("#7F8C9E","#C68350","#597B93","#157C72","#6651A0")
    names=("Decoder","Counts","Short cache","Long cache","Recurrent")
    for i,(arm,color,label) in enumerate(zip(arms,colors,names)):
        v=[r["domains"][b]["all"]["nll"][arm] for b in books]
        bars=left.bar(np.arange(2)+(i-2)*.15,v,.14,color=color,label=label)
        left.bar_label(bars,fmt="%.2f",padding=1,fontsize=7)
    left.set_xticks(np.arange(2),labels)
    left.set(ylabel="Held loss (nats per byte)",ylim=(0,3.2),title="Transfer by held book")
    left.legend(frameon=False,ncols=2,fontsize=7,loc="upper center")
    keys=("long_over_short","far_alignment","recurrent_over_stateless","refit","state_ablation")
    for i,k in enumerate(keys):
        for j,b in enumerate(books):
            a=(sensitivity[b]["recurrent_over_stateless"] if k=="refit"
               else r["domains"][b]["all"]["contrasts"][k])
            v=a["gain"]
            lo,hi=a["ci95"]
            center.errorbar(v,i+(j-.5)*.18,xerr=[[v-lo],[hi-v]],fmt="o",capsize=3,
                            c=colors[3+j],label=labels[j] if i==0 else None)
    center.axvline(0,c="#8C9BA3",lw=.8)
    center.set_yticks(range(5),["Long over short","Real far records over sham",
                               "Original recurrent fit","Converged recurrent refit",
                               "Original state retained"])
    center.invert_yaxis()
    center.set(xlabel="Gain (nats per byte)",title="What the memory uses")
    center.legend(frameon=False,fontsize=7)
    index=np.arange(len(t["state"]))
    for key,color,label in [("full",colors[4],"Trace retained"),("reset",colors[2],"Trace erased")]:
        v=np.array(t["gates"][key])
        right.plot(index,np.where(v>0,v,np.nan),color=color,lw=1.6,label=label)
    right.axhline(t["fixed_gate"],ls=":",color=colors[3],label="Fixed gate")
    right.set(xlabel="Position in development window",ylabel="Probability assigned to cache",
              title="Development trace from original fit",ylim=(0,.78))
    right.legend(frameon=False,fontsize=7)
    for ax in (left,center,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.16)
    fig.savefig(figure,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path);p.add_argument("trace",type=Path)
    p.add_argument("refit",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    plot(a.result,a.trace,a.refit,a.figure)
