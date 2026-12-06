"""Show fixed-dose response and crossed expert attribution."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE="#246488"
BROWN="#ad653c"
GREEN="#287864"


def plot(root,out):
    j=json.loads((root/"summary.json").read_text())
    fig,axes=plt.subplots(1,3,figsize=(14.7,4.6),layout="constrained")
    dose=np.asarray(j["dose"])*100
    visible=dose<=25
    for ax,name,title in zip(axes[:2],("fomc","books"),("2021 FOMC minutes","Held books, pooled")):
        series=j["panels"][name]["cells"]
        for base,label,col in (("ss","Small decoder",BLUE),("pp","DistilGPT-2",BROWN)):
            for gate,style in (("00","--"),("11","-")):
                vals=np.asarray(series[base+gate]["curve_gains"])*1000
                ax.plot(dose[visible],vals[visible],style,marker="o",ms=3.5,color=col,
                        label=f"{label}, {'earlier' if gate=='00' else 'small-model'} gates")
        ax.set(xlabel="Independent backoff (%)",ylabel="Loss reduction over hard retention (millinats/subword)",
               title=title)
        ax.axvline(100*j["backoff"],ls=":",color="#555555",lw=.9)
        if name == "books": ax.legend(fontsize=7.8,loc="center right")
    axis=axes[2]
    for i,name in enumerate(("fomc","books")):
        d=j["panels"][name]["contrasts"]
        configs=(("current_11","Current local expert",BLUE),("previous_11","Previous local expert",GREEN),
                 ("gates_pp","Gate pair, DistilGPT-2",BROWN))
        for k,(key,label,col) in enumerate(configs):
            stat=d[key]; point=1000*stat["gain"]; lo,hi=np.asarray(stat["ci95"])*1000
            axis.errorbar(point,i+(k-1)*.19,xerr=[[point-lo],[hi-point]],color=col,marker="o",
                          linestyle="none",ms=4,capsize=3,label=label if i==0 else None)
    axis.set(title="What changes the backoff gain?",xlabel="Effect on backoff gain (millinats/subword)",
             yticks=(0,1),yticklabels=("FOMC minutes","Books"),ylim=(1.5,-.5))
    axis.axvline(0,color="#555555",lw=.8)
    axis.legend(fontsize=8,loc="lower right")
    for ax in axes:
        ax.axhline(0,color="#767676",lw=.7) if ax is not axis else None
        ax.grid(alpha=.19)
        ax.set_axisbelow(True)
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(a.root,a.out)
