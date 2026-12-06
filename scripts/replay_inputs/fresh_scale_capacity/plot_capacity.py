"""Plot fresh scale transfer, asymmetric capacity, and available successors."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(r,path,transcript=None):
    fig,ax=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    groups=("transcripts","books")
    labels=("RBA transcripts","Three books")
    colors=("#285c8c","#ae6843")
    methods=("raw_over_lexical","scale_over_lexical","native_over_lexical","scale_over_raw")
    names=("Unscaled vs. lexical","Rescaled vs. lexical","Native fit vs. lexical","Rescaled vs. unscaled")
    cells=("24_12","12_24","24_24","interaction")
    cap_names=("Widen current","Widen retained","Widen both","Interaction")
    for i,(group,label,color) in enumerate(zip(groups,labels,colors)):
        a=r["effects"]["neo"]["12_12"][group]
        rows=[a[k] for k in methods]
        x=np.array([x["gain"] for x in rows])*1000
        band=np.array([x["ci95"] for x in rows]).T*1000
        ax[0].errorbar(x,np.arange(len(rows))+(i-.5)*.24,xerr=np.abs(band-x),fmt="o",capsize=2,color=color,label=label)
        a=r["capacity"]["distil"][group]
        rows=[a[k] for k in cells]
        x=np.array([x["gain"] for x in rows])*1000
        band=np.array([x["ci95"] for x in rows]).T*1000
        ax[1].errorbar(x,np.arange(len(rows))+(i-.5)*.24,xerr=np.abs(band-x),fmt="o",capsize=2,color=color)
        cohort=("rba",) if i==0 else ("adams","twain","jacobs")
        n=sum(r["scores"]["distil"]["12_12"]["881431"][p]["targets"] for p in cohort)
        counts=[sum(r["stats"]["distil"][p][k]["eligible"] for p in cohort) for k in ("12_12","12_24")]
        if transcript is None:
            ax[2].bar(np.arange(2)+(i-.5)*.32,np.asarray(counts)/n*100,width=.28,color=color)
    ax[0].set(yticks=np.arange(4),yticklabels=names,title="Frozen coefficient transfer",
              xlabel="Paired Neo NLL gain (millinats/subword)")
    ax[1].set(yticks=np.arange(4),yticklabels=cap_names,title="Separate current and retained capacity",
              xlabel="Paired Distil NLL gain (millinats/subword)")
    if transcript is None:
        ax[2].set(xticks=np.arange(2),xticklabels=["12 retained slots","24 retained slots"],
                  title="Correct token among competing records",ylabel="Share of targets (%)")
    else:
        categories=("separator","speaker_label","speech_body")
        for i,(m,color,name) in enumerate(zip(("distil","neo"),colors,("DistilGPT-2","GPT-Neo"))):
            by=transcript["strata"][m]
            w=np.array([by[k]["gain_contribution_all_targets"] for k in categories])*1000
            ax[2].bar(np.arange(3)+(i-.5)*.33,w,width=.30,color=color,label=name)
        ax[2].axhline(0,color=".5",lw=1)
        ax[2].set(xticks=np.arange(3),xticklabels=("Whitespace","Speaker labels","Speech prose"),
                  title="Where transcript gains come from",ylabel="Contribution (millinats per transcript subword)")
        ax[2].legend(frameon=False,fontsize=8)
    for a in ax[:2]:
        a.axvline(0,color=".5",lw=1)
        a.invert_yaxis()
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",color=".87",lw=.55)
    ax[0].legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2)
    fig.savefig(path,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("infile")
    p.add_argument("out")
    p.add_argument("--transcript")
    a=p.parse_args()
    with open(a.infile) as f:
        results=json.load(f)
    detail=None
    if a.transcript:
        with open(a.transcript) as f:
            detail=json.load(f)
    plot(results,a.out,detail)
