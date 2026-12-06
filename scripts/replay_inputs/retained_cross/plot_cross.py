"""Plot fixed-backoff benefit, support failures, and crossed attribution."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOMAINS=(("canada","Canada"),("books","Books"),("shelley","Shelley"),("london","London"),("dickens","Dickens"))
COLORS={"small":"#246488","pretrained":"#ad653c","decoder":"#246488","cache":"#287864","interaction":"#ad653c"}


def point(axis, report, y, label, color, marker="o", scale=1):
    mean=report["gain"]*scale
    lo,hi=np.asarray(report["ci95"])*scale
    axis.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],marker=marker,linestyle="none",ms=4,capsize=3,
                  color=color,label=label)


def render(root,out):
    s=json.loads((root/"summary.json").read_text())
    fig,(a,b,c)=plt.subplots(1,3,figsize=(14.6,4.4),layout="constrained")
    for i,(name,label) in enumerate(DOMAINS):
        small=s["crossed"][name]["correction"]["average"]
        pretrained=s["pretrained"][name]["correction"]["average"]
        for axis,field,scale in ((a,"all",1000),(b,"different_record_only",1)):
            if "gain" in small[field]:
                point(axis,small[field],i-.13,"Paired small decoders" if i==0 else None,COLORS["small"],scale=scale)
            if "gain" in pretrained[field]:
                point(axis,pretrained[field],i+.13,"Frozen DistilGPT-2" if i==0 else None,COLORS["pretrained"],marker="s",scale=scale)
    for axis in (a,b):
        axis.set(yticks=range(len(DOMAINS)),yticklabels=[label for _,label in DOMAINS])
        axis.invert_yaxis()
    a.set(title="All scored subwords",xlabel="Backoff gain over hard retention (millinats)")
    b.set(title="Correct successor in a ruled-out record",xlabel="Backoff gain over hard retention (nats)")
    for i,(domain,title) in enumerate(DOMAINS[:2]):
        report=s["crossed"][domain]["independent_cross"]
        for j,(field,label) in enumerate((("decoder","Decoder"),("cache","Cache scalars"),("interaction","Interaction"))):
            point(c,report[field],i+(j-1)*.19,label if i==0 else None,COLORS[field],scale=1000)
    c.set(title="Crossing the two trained fits",xlabel="Loss contribution (millinats/subword)",
          yticks=(0,1),yticklabels=("Canada","Books"),ylim=(1.5,-.5))
    for axis in (a,b,c):
        axis.axvline(0,color="#555555",lw=.8)
        axis.grid(alpha=.19)
        axis.set_axisbelow(True)
        axis.legend(fontsize=8,loc="best")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    render(args.root,args.out)
