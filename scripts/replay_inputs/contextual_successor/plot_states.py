"""Plot paired likelihood and the size of full-dimensional cosine differences."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(result, path, fresh=None):
    fig, ax = plt.subplots(1, 3, figsize=(15,4.4), layout="constrained")
    sections=[result["contrasts"][k] for k in ("dev","england","books")]
    names=["OpenStax, cross-fit","UK minutes 2025, opened","Books, opened"]
    if fresh is not None:
        sections.extend(fresh["contrasts"][k] for k in ("minutes2023","books"))
        names.extend(("UK minutes 2023, fresh","Books, fresh"))
    specs=(("control","Prior prefix score","#266188"),
           ("permuted","Shuffled contextual score","#925c73"),
           ("outer_edit","Edited historical prefix","#33765f"))
    for i,(key,label,color) in enumerate(specs):
        vals=[s[f"context_over_{key}"] for s in sections]
        point=np.array([v["gain"] for v in vals])*1000
        bounds=np.array([v["ci95"] for v in vals]).T*1000
        ax[0].errorbar(point,np.arange(len(names))+(i-1)*.18,xerr=np.abs(bounds-point),fmt="o",
                       label=label,color=color,capsize=2)
    ax[0].axvline(0,color=".5",lw=1)
    ax[0].axvline(.25,color=".3",lw=1,ls=":")
    if fresh is not None:
        ax[0].axhline(2.5,color=".85",lw=1)
    ax[0].set(yticks=range(len(names)),yticklabels=names,ylim=(len(names)-.5,-.5),
              xlabel="Contextual likelihood gain (millinats/subword)",title="Does context improve the read?")
    ax[0].legend(title="Baseline",loc="upper center",bbox_to_anchor=(.5,-.21),
                 ncol=2,frameon=False,fontsize=8,title_fontsize=8)

    panels=("dev","england","vanloon","washington")
    labels=("OpenStax","UK minutes","Van Loon","Washington")
    palette=("#277796","#ad6e2f","#795e9c","#35876e")
    for axis,field,title,ylabel in (
        (ax[1],"median_within_query_cosine_sd","How much cosine varies within a record list","Median within-list cosine SD"),
        (ax[2],"median_absolute_cosine_change_after_content_edit","How much the older prefix moves cosine","Median absolute cosine change")):
        for p,label,color in zip(panels,labels,palette):
            d=result["geometry"][p]
            axis.plot(d["layer_indices"],d[field],"o-",label=label,color=color,alpha=.9)
        axis.set(xticks=[0,2,4,6],xlabel="Frozen DistilGPT-2 layer",ylabel=ylabel,title=title)
    ax[2].legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=2,frameon=False,fontsize=8)
    for axis in ax:
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y",color=".9",linewidth=.6)
    fig.savefig(path,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--fresh")
    a=p.parse_args()
    with open(a.input) as f:
        opened=json.load(f)
    fresh=None
    if a.fresh:
        with open(a.fresh) as f:
            fresh=json.load(f)
    plot(opened,a.output,fresh)
