"""Plot archived fixed-selector logit interpolation without selecting a test arm."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS=(("factorized","Factorized","#177c70"),
      ("mixture","Mixture","#a45131"),
      ("adapter_only","Adapter only","#536c8f"))
BG="#f7f8f4"
INK="#243a4b"


def plot(data,path):
    assert [r["seed"] for r in data]==[220517,220531,220549]
    assert all(r["targets"]==16384 and r["source"]=="archival-validation" for r in data)
    fig,(a,b)=plt.subplots(1,2,figsize=(11.2,4.8),facecolor=BG)
    fig.subplots_adjust(left=.10,right=.96,bottom=.24,top=.73,wspace=.31)
    fig.text(.064,.925,"A smaller logit step reduces archived loss",weight="bold",fontsize=18,color=INK)
    fig.text(.064,.843,"The trained shortlist and readout stay fixed at every scale",fontsize=10,color=INK)
    for ax in (a,b):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y",color="#dce8e3",lw=.8)
        ax.set_axisbelow(True)
        ax.axhline(0,color="#8d9e9c",lw=.8)
    for key,label,color in ARMS:
        series=[r["values"][key] for r in data]
        x=[r["scale"] for r in series[0]]
        assert x==[0,.125,.25,.5,1]
        z=np.asarray([[p["nll"] for p in row] for row in series])
        gains=1000*(z[:, :1]-z)
        kl=1000*np.asarray([[p["native_kl"] for p in row] for row in series])
        a.plot(x,gains.mean(0),color=color,marker="o",ms=4,label=label)
        a.fill_between(x,gains.min(0),gains.max(0),color=color,alpha=.15)
        b.plot(x,kl.mean(0),color=color,marker="o",ms=4)
    a.set_title("Likelihood gain relative to zero update",loc="left",weight="bold",color=INK,fontsize=11)
    b.set_title("Change from the native distribution",loc="left",weight="bold",color=INK,fontsize=11)
    a.set_ylabel("NLL gain (millinats/token)",color=INK,fontsize=9)
    b.set_ylabel("KL divergence (millinats/token)",color=INK,fontsize=9)
    for ax in (a,b):
        ax.set_xticks([0,.125,.25,.5,1],labels=["0","⅛","¼","½","1"])
        ax.set_xlabel("Scale of the trained logit update",color=INK,fontsize=9)
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.54,.03),
               frameon=False,ncols=3,fontsize=9)
    fig.savefig(path,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    plot(json.loads(a.receipt.read_text()),a.figure)
