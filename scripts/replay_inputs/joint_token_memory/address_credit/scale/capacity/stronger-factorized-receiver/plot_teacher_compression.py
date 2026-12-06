"""Audit paired archived loss sums and visualize the two teacher projection metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RANKS=(8,32,128)
METRICS=(("euclidean","Euclidean state PCA","#a45131"),
         ("weighted","Probability-weighted logit PCA","#177c70"))
BG="#f7f8f4"
INK="#243a4b"


def analyze(receipt,group):
    assert receipt["source"]=="archival-validation"
    assert receipt["train_targets"]==65536 and receipt["validation_targets"]==16384
    assert tuple(receipt["rank_counts"])==RANKS
    same=np.asarray(group)
    assert same.shape==(128,)
    members=np.unique(same)
    A=(same[None,:]==members[:,None]).astype(float)
    n=A.sum(-1)*128
    vals=receipt["window_nll"]
    sums={k:A@np.array([v[k] for v in vals]) for k in receipt["means"]}
    for k,v in sums.items():
        np.testing.assert_allclose(v.sum()/n.sum(),receipt["means"][k],atol=1e-12,rtol=0)
    gen=np.random.default_rng(103519)
    draws=gen.multinomial(len(members),np.repeat(1/len(members),len(members)),size=10000)
    denom=draws@n
    output={}
    for rank in RANKS:
        e=f"euclidean/{rank}"
        w=f"weighted/{rank}"
        diff=sums[e]-sums[w]
        sample=(draws@diff)/denom
        output[str(rank)]=dict(weighted_gain=float(diff.sum()/n.sum()),
             interval=np.quantile(sample,[.025,.975]).tolist())
        for k in (e,w):
            short,full,kmean=(receipt["means"][m] for m in ("short","full",k))
            np.testing.assert_allclose((short-kmean)/(short-full),
                                       receipt["recovered_nll_fraction"][k],atol=1e-12,rtol=0)
    return dict(source="archival-validation",groups=len(members),draws=10000,rank_comparisons=output,
                values={k:v for k,v in receipt.items() if k!="window_nll"})


def plot(result, path):
    fig,(a,b)=plt.subplots(1,2,figsize=(11.7,4.8),facecolor=BG)
    fig.subplots_adjust(left=.11,right=.967,top=.73,bottom=.23,wspace=.29)
    fig.text(.061,.928,"Which directions carry the longer-context signal?",fontsize=19,weight="bold",color=INK)
    fig.text(.061,.849,"Train-only bases and archived validation · exact full-context residual supplied to both",
             fontsize=10,color=INK)
    for ax in (a,b):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dce8e3")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
        ax.set_xticks(range(3),labels=[str(r) for r in RANKS])
        ax.set_xlabel("Residual rank")
        ax.set_ylim(0,100)
    a.set_title("Recovered next-token loss gap",loc="left",weight="bold",color=INK,fontsize=11)
    a.set_ylabel("Share of full-context gain (%)")
    b.set_title("Preserved hidden-state energy",loc="left",weight="bold",color=INK,fontsize=11)
    b.set_ylabel("Share of original residual energy (%)")
    vars=result["values"]
    for i,(k,label,color) in enumerate(METRICS):
        positions=np.arange(len(RANKS))+(i-.5)*.29
        for ax,metric in ((a,"recovered_nll_fraction"),(b,"energy_fraction")):
            values=np.array([vars[metric][f"{k}/{r}"] for r in RANKS])*100
            ax.bar(positions,values,width=.24,color=color,alpha=.79,label=label)
            for x,y in zip(positions,values,strict=True):
                ax.text(x,y+2,f"{y:.1f}",ha="center",color=INK,fontsize=8)
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.52,.044),
               frameon=False,ncols=2)
    fig.savefig(path,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("receipt","window_groups","summary","figure"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    result=analyze(json.loads(a.receipt.read_text()),json.loads(a.window_groups.read_text()))
    a.summary.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    plot(result,a.figure)
