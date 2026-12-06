"""Show dose effects and the layer geometry of fixed-weight context edits."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(d, path):
    fig, axes = plt.subplots(1, 3, figsize=(15,4.5), layout="constrained")
    minutes, books = (d["aggregate"][k] for k in ("minutes2023","books"))
    colors=("#285c8c","#af6942")
    for p,label,color in zip((minutes,books),("UK minutes","Pooled books"),colors):
        ks=np.array([2,4,6,12,24,32])
        sub=[p["costs"][f"key{k}"] for k in ks[:-1]]+[{"gain":0,"ci95":[0,0]}]
        gains=np.asarray([x["gain"] for x in sub])*1000
        ranges=np.asarray([x["ci95"] for x in sub]).T*1000
        axes[0].plot(ks,gains,"o-",color=color,label=label)
        axes[0].fill_between(ks,ranges[0],ranges[1],color=color,alpha=.14)
    axes[0].axhline(0,color=".42",lw=.8)
    axes[0].axhline(.25,color=".6",lw=.8,ls=":")
    axes[0].axhline(-.25,color=".6",lw=.8,ls=":")
    axes[0].set(xticks=[2,6,12,24,32],xlabel="Historical key tokens kept",
                ylabel="Additional NLL (millinats/subword)",title="Masking older key text")
    axes[0].legend(frameon=False)

    cases=("key6","query6","both6","within","foreign")
    ticks=("Keep 6 key tokens","Keep 6 query tokens","Keep 6 on both sides",
           "Replace older key, same list","Replace older key, other genre")
    for i,(p,label,color) in enumerate(zip((minutes,books),("UK minutes","Pooled books"),colors)):
        val=[p["costs"][k] for k in cases]
        y=np.arange(len(cases))+(i-.5)*.26
        v=np.asarray([x["gain"] for x in val])*1000
        c=np.asarray([x["ci95"] for x in val]).T*1000
        axes[1].errorbar(v,y,xerr=np.abs(c-v),color=color,fmt="o",capsize=2,label=label)
    axes[1].axvline(0,color=".42",lw=.8)
    axes[1].set(yticks=np.arange(len(cases)),yticklabels=ticks,
                xmargin=.1,xlabel="Additional NLL (millinats/subword)",title="Masking and matched replacements")
    axes[1].invert_yaxis()

    for k,label,color in [("key6","Six key tokens",colors[0]),("query6","Six query tokens","#586b43"),
                          ("within","Same-list replacement","#8a6898"),("foreign","Other-genre replacement",colors[1])]:
        revisions=d["geometry"]["minutes2023"][k]["median_abs_cosine_delta"]
        axes[2].plot([0,2,4,6],revisions,"o--" if k=="query6" else "o-",label=label,color=color)
    axes[2].set(xticks=[0,2,4,6],xlabel="Frozen DistilGPT-2 layer",ylabel="Median absolute cosine change",
                title="What the edits change on minutes")
    axes[2].legend(frameon=False,fontsize=8,loc="upper left")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color=".88",lw=.5)
    fig.savefig(path,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("figure")
    a=p.parse_args()
    with open(a.source) as f:
        plot(json.load(f),a.figure)
