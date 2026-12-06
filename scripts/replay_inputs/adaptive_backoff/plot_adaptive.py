"""Show held matched comparisons, chosen policy weights and teacher calibration."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAIRS=(("fomc","2026 minutes"),("books","Books, pooled"),("bronte","Brontë"),("wells","Wells"))
BLUE="#246488"
BROWN="#ad653c"
GREEN="#287864"


def point(axis,y,stat,color,marker,label):
    value=1000*stat["gain"]
    lo,hi=np.asarray(stat["ci95"])*1000
    axis.errorbar(value,y,xerr=[[value-lo],[hi-value]],marker=marker,linestyle="none",
                  color=color,ms=4,capsize=3,label=label)


def render(root,output):
    report=json.loads((root/"summary.json").read_text())["panels"]
    fig,(gain,policy,cal)=plt.subplots(1,3,figsize=(14.8,4.6),layout="constrained")
    for i,(key,human) in enumerate(PAIRS):
        section=report[key]
        for j,(model,color,text,marker) in enumerate((("learned",BLUE,"Learned gate","o"),("proxy",BROWN,"No-fit teacher optimum","s"))):
            point(gain,i+(j-.5)*.26,section["contrasts"][model+"_over_constant"]["all"],color,marker,text if i==0 else None)
            d=section["routing"][model]
            q=np.asarray(d["eligible_quantiles"])*100
            policy.errorbar(q[1],i+(j-.5)*.26,xerr=[[q[1]-q[0]],[q[2]-q[1]]],
                            marker=marker,linestyle="none",ms=4,capsize=3,color=color,
                            label=text if i==0 else None)
    for i,(key,color,label) in enumerate((("fomc",GREEN,"2026 minutes"),("books",BLUE,"Books, pooled"))):
        cells=report[key]["calibration"]
        ids=sorted(cells,key=int)
        cal.plot([int(k)+1 for k in ids],[cells[k]["realized_fixed_gain"]*1000 for k in ids],
                 marker="o",ms=4,color=color,label=label)
    gain.axvline(0,color="#6e6e6e",lw=.8)
    cal.axhline(0,color="#6e6e6e",lw=.8)
    for axis in (gain,policy):
        axis.set(yticks=np.arange(len(PAIRS)),yticklabels=[h for _,h in PAIRS])
        axis.invert_yaxis()
    gain.set(title="Can adaptive backoff beat a constant?",xlabel="Loss reduction vs. tuned constant (millinats/subword)")
    policy.set(title="How much do the policies vary?",xlabel="Backoff among supported rows (%)")
    cal.set(title="Does the teacher slope rank realized gains?",xlabel="Development slope bin (low to high)",
            ylabel="Gain of 3.125% backoff (millinats/subword)")
    for axis in (gain,policy,cal):
        axis.grid(alpha=.2)
        axis.set_axisbelow(True)
        if axis is not policy: axis.legend(fontsize=8,loc="lower left" if axis is gain else "upper left")
    fig.savefig(output,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    render(a.root,a.output)
