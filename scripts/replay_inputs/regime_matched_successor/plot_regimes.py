"""Plot held-group learning curves and what the record-level penalty changes."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(result, path, transfer=None):
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    seeds=sorted(result["history"])
    steps=np.array([0,20,60,120,240])
    styles=(
        ("full_full","Full specialist","#2c608f"),
        ("short_short","Six-token specialist","#ad623f"),
        ("shared_short","Shared score, six tokens","#567d58"),
        ("stable_short","Shared + KL, six tokens","#8d5990"),
        ("product_full","Displacement product","#575263"),
    )
    for name,label,color in styles:
        values=np.array([[result["history"][s]["dev"][str(t)]["nll"]["lexical_full"]
                         -result["history"][s]["dev"][str(t)]["nll"][name] for t in steps] for s in seeds])*1000
        axes[0].plot(steps,values.mean(0),"o-",color=color,label=label)
        axes[0].fill_between(steps,values.min(0),values.max(0),color=color,alpha=.15)
    axes[0].axhline(0,color=".5",lw=.8)
    axes[0].axhline(.25,color=".5",ls=":",lw=.8)
    axes[0].set(xlabel="Training steps",ylabel="Gain over lexical (millinats/subword)",
                title="Learning on unseen textbook chapters")
    axes[0].legend(frameon=False,fontsize=8,loc="center right",bbox_to_anchor=(1.,.72))

    for name,label,color in (("shared_full","Shared score","#567d58"),("stable_full","Shared + KL","#8d5990")):
        values=np.array([[result["history"][s]["dev"][str(t)]["symmetric_kl"][name]
                          for t in steps] for s in seeds])
        axes[1].plot(steps,values.mean(0),"o-",color=color,label=label)
        axes[1].fill_between(steps,values.min(0),values.max(0),color=color,alpha=.15)
    axes[1].set(xlabel="Training steps",ylabel="Symmetric KL (nats per ambiguous read)",
                title="Agreement across context lengths")
    axes[1].legend(frameon=False,fontsize=8)

    primary=[("full_over_lexical","Full","#2c608f"),("short_over_lexical","Six tokens","#ad623f"),
             ("full_at_short_over_lexical","Full fit → six tokens","#6d507e"),
             ("short_over_full","Six-token fit vs. full fit","#33745d")]
    sections=[result["contrasts"][k] for k in ("dev","england","books")]
    labels=["OpenStax","UK minutes, opened","Books, opened"]
    if transfer is not None:
        sections.extend(transfer["contrasts"][k] for k in ("ecb","books"))
        labels.extend(("ECB accounts, fresh","Books, fresh"))
    for i,(name,label,color) in enumerate(primary):
        rows=[(j,p[name]) for j,p in enumerate(sections) if name in p]
        cells=[c for _,c in rows]
        means=np.array([n["gain"] for n in cells])*1000
        bands=np.array([n["ci95"] for n in cells]).T*1000
        ys=np.array([j for j,_ in rows])+(i-1.5)*.15
        axes[2].errorbar(means,ys,xerr=np.abs(bands-means),fmt="o",color=color,capsize=2,label=label)
    axes[2].axvline(0,color=".5",lw=.8)
    if transfer is not None:
        axes[2].axhline(2.5,color=".82",lw=.8)
    axes[2].set(yticks=range(len(labels)),yticklabels=labels,
                xlabel="Paired gain (millinats/subword)",title="Matched context training across sources")
    axes[2].invert_yaxis()
    axes[2].legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color=".9",lw=.5)
    fig.savefig(path,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores")
    p.add_argument("figure")
    p.add_argument("--transfer")
    a=p.parse_args()
    with open(a.scores) as f:
        result=json.load(f)
    extra=None
    if a.transfer:
        with open(a.transfer) as f:
            extra=json.load(f)
    plot(result,a.figure,extra)
