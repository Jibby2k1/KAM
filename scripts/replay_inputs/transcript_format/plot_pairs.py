"""Plot the held formatting comparison and why adding records changes likelihood."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(r,out):
    fig,ax=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    colors=("#285f91","#ad673f")
    forms=("raw","flat","speaker_seams","prose_seams")
    cases=("Raw","Flat","Speaker-adjacent","Within prose")
    title_labs=("DistilGPT-2","GPT-Neo")
    groups=("new_supported","old_supported_help","old_supported_hurt","no_support_both")
    pieces=("New hit","Existing hit, improves","Existing hit, worsens","No hit in either list")
    for i,(m,label,color) in enumerate(zip(("distil","neo"),title_labs,colors)):
        d=r["summary"][m]["2026"]
        a=[d["estimated"][key]["24_12"] for key in forms]
        x=np.array([v["gain"] for v in a])*1000
        band=np.array([v["ci95"] for v in a]).T*1000
        ax[0].errorbar(np.arange(len(forms))+(i-.5)*.24,x,yerr=np.abs(band-x),fmt="o",color=color,capsize=2,label=label)
        source=[(k,v) for k,v in r["dates"][m].items() if k.startswith("2026")]
        for date,x in source:
            ax[1].plot([0,1],[x[j]["gain"]["24_12"]*1000 for j in ("raw","flat")],color=color,alpha=.26,lw=.8)
        ax[1].plot([0,1],[d["estimated"][j]["24_12"]["gain"]*1000 for j in ("raw","flat")],
                   "o-",color=color,lw=2)
        vals=[sum(row["flat"]["reachability"][k]["gain_sum"] for _,row in source)/d["targets"]*1000 for k in groups]
        ax[2].barh(np.arange(len(groups))+(i-.5)*.34,vals,height=.29,color=color)
    ax[0].axhline(.001*1000,ls=":",color=".4",lw=1)
    ax[0].set(xticks=np.arange(len(forms)),xticklabels=cases,
              ylabel="Gain (millinats per aligned subword)")
    ax[0].tick_params(axis="x",rotation=12)
    ax[0].set_title("Fresh capacity gain by format", pad=28)
    ax[0].legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0))
    ax[1].set(xticks=[0,1],xticklabels=["Raw","Flat"],xlim=(-.2,1.2),
              ylabel="Gain (millinats per aligned subword)",title="Paired results across conferences")
    ax[2].set(yticks=np.arange(len(groups)),yticklabels=pieces,
              xlabel="Contribution (millinats per aligned subword)",title="What the flat read gains and loses")
    ax[2].invert_yaxis()
    ax[2].axvline(0,color=".5",lw=.9)
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",color=".89",lw=.55)
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("infile")
    p.add_argument("out")
    a=p.parse_args()
    with open(a.infile) as f:
        plot(json.load(f),a.out)
