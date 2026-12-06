"""Show same-read held loss, local prediction drift, and the gradient substrate."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS=(881431,881449,881461)
AGES=(0,128,256,512,768,1024)
BLUE="#245f89"
GREEN="#2b8168"
BROWN="#a75a45"


def render(root,path):
    s=json.loads((root/"summary.json").read_text())["panels"]
    seals=[json.loads((root/f"seed-{n}/seal.json").read_text()) for n in SEEDS]
    g=json.loads((root/"gradient-summary.json").read_text())["seeds"]
    fig,(dev,held,grad)=plt.subplots(1,3,figsize=(14.7,4.4),layout="constrained")
    x=np.asarray(AGES)*512/1000
    for arm,label,color in (("contrast","Signed contrast + KL",BLUE),("retained","Retained NLL + KL",GREEN),
                            ("independent","Independent NLL + KL",BROWN)):
        samples=[]
        for seal in seals:
            points=seal["arms"][arm]["checkpoints"]
            base=points["0"]["nll"]["plain"]
            samples.append([(points[str(a)]["nll"]["plain"]-base)*1000 for a in AGES])
        samples=np.asarray(samples)
        dev.plot(x,samples.mean(0),marker="o",ms=3,label=label,color=color)
        dev.fill_between(x,samples.min(0),samples.max(0),color=color,alpha=.14)
    dev.axhline(1,ls=":",lw=.8,color="#555555")
    dev.axhline(0,lw=.7,color="#555555")
    dev.set(title="Local prediction on development",xlabel="Training targets (thousands)",
            ylabel="Loss increase (millinats/subword)")
    for i,(cohort,title) in enumerate((("england","UK minutes"),("books","Books, pooled"))):
        choices=(("contrast_over_frozen","Selected contrast",BLUE,"o"),
                 ("contrast_final_over_frozen","Final contrast",BROWN,"^"),
                 ("proper_retained_over_frozen","Selected anchored retained NLL",GREEN,"s"))
        for j,(key,label,col,marker) in enumerate(choices):
            stat=s[cohort]["contrasts"][key]["all"]
            val=stat["gain"]*1000
            lo,hi=np.asarray(stat["ci95"])*1000
            held.errorbar(val,i+(j-1)*.22,xerr=[[val-lo],[hi-val]],color=col,fmt=marker,capsize=3,ms=4,
                          label=label if i==0 else None)
    held.axvline(0,lw=.8,color="#555555")
    held.axvline(1,ls=":",lw=.8,color="#555555")
    held.set(title="Held performance with the same read",xlabel="Gain over frozen decoder (millinats/subword)",
             yticks=(0,1),yticklabels=("UK minutes","Books, pooled"),ylim=(1.57,-.5))
    times=(0,128,1024)
    pairs=(("aggregate",BLUE,"Across the opened source"),("median",GREEN,"Median document"))
    for mode,col,label in pairs:
        data=np.array([[g[str(n)][str(t)]["aggregate"]["contrast_ratio"] if mode=="aggregate"
                         else g[str(n)][str(t)]["document_ratio_quantiles"][1] for t in times] for n in SEEDS])
        grad.plot(np.asarray(times)*512/1000,100*data.mean(0),marker="o",color=col,ms=4,label=label)
        grad.fill_between(np.asarray(times)*512/1000,100*data.min(0),100*data.max(0),color=col,alpha=.14)
    grad.set(title="Size of the memory-specific gradient",xlabel="Original fit targets (thousands)",
             ylabel="Contrast norm / independent gradient norm (%)")
    for a in (dev,held,grad):
        a.grid(alpha=.18)
        a.set_axisbelow(True)
        a.legend(fontsize=7.8)
    fig.savefig(path,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    render(a.root,a.out)
