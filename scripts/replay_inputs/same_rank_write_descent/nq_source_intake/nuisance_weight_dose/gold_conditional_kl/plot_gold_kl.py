"""Render the exact KL decomposition and simultaneous contrast intervals."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

KEYS=("total_kl","gold_event_kl","weighted_other_kl","weighted_other_minus_gold_excess")
NAMES=("Whole vocabulary","Gold token vs. all others","Within the other tokens","Other minus gold excess")


def plot(source,out):
    fig,ax=plt.subplots(figsize=(10,4.7))
    fig.subplots_adjust(left=.30,right=.97,top=.73,bottom=.21)
    axis=np.arange(len(KEYS))
    ratios=source["analysis"]["contrasts_protected_minus_sham"]
    for route,color,name,offset in (("top4-odd","#ad533b","Odd-correction route",-.13),
                                   ("top4-silu","#157a85","SiLU route",.13)):
        points=np.array([ratios[route][key]["mean"]*1000 for key in KEYS])
        ci=np.array([ratios[route][key]["simultaneous_paired_ci95"] for key in KEYS])*1000
        ax.errorbar(points,axis+offset,xerr=np.abs(ci.T-points),fmt="o",capsize=3,color=color,
                    lw=1.5,ms=5,label=name)
    ax.set_yticks(axis,NAMES)
    ax.invert_yaxis()
    ax.axvline(0,color="#566982",lw=.8)
    ax.set_xlabel("Protected minus sham divergence (millinats per token)")
    ax.grid(axis="x",alpha=.18)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.legend(frameon=False,loc="upper left")
    fig.text(.06,.95,"Where the extra prediction change comes from",va="top",
             weight="bold",fontsize=17,color="#142539")
    fig.text(.06,.85,"Evidence removed from 24 Natural Questions articles. Three matched fits per route.",
             va="top",fontsize=10,color="#526277")
    fig.text(.06,.065,"Bars show simultaneous 95% intervals across both routes and all four contrasts.",
             fontsize=9,color="#526277")
    for ext in ("png","pdf"):
        fig.savefig(out.with_suffix("."+ext),dpi=150,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("grade",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    plot(json.loads(args.grade.read_bytes()),args.out)
