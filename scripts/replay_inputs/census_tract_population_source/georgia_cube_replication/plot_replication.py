"""Compare simultaneous interaction intervals from the independent county cohorts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

KEYS=("j_pb_a0_target","j_pb_a1_target","k_target","k_target_minus_generic")
NAMES=("Prompt × bridge, stock colon","Prompt × bridge, edited colon",
       "Change across colon states","Change adjusted for other-row edit")


def plot(texas,georgia,out):
    fig,ax=plt.subplots(figsize=(10,4.7))
    fig.subplots_adjust(left=.32,right=.97,top=.73,bottom=.21)
    axis=np.arange(len(KEYS))
    for source,color,name,offset in ((texas,"#667789","Texas",-.13),(georgia,"#157a85","Georgia",.13)):
        rows=source["analysis"]["primary"]
        points=np.array([rows[k]["mean_native_logits"] for k in KEYS])
        ci=np.array([rows[k]["simultaneous_ci95"] for k in KEYS])
        ax.errorbar(points,axis+offset,xerr=np.abs(ci.T-points),fmt="o",capsize=3,color=color,
                    lw=1.5,ms=5,label=name)
    ax.set_yticks(axis,NAMES)
    ax.invert_yaxis()
    ax.axvline(0, color="#566982",lw=.8)
    ax.set_xlabel("Change in donor–host score difference (logits)")
    ax.grid(axis="x",alpha=.18)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.legend(frameon=False,loc="lower right")
    fig.text(.06,.95,"The colon changes the interaction on a second source",va="top",
             weight="bold",fontsize=17,color="#142539")
    fig.text(.06,.85,"24 new Georgia counties compared with 24 Texas counties in the same frozen Llama reader.",
             va="top",fontsize=10,color="#526277")
    fig.text(.06,.065,"Bars show simultaneous 95% intervals within each source.",fontsize=9,color="#526277")
    for ext in ("png","pdf"):
        fig.savefig(out.with_suffix("."+ext),dpi=150,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for field in ("texas","georgia","out"):
        p.add_argument(field,type=Path)
    args=p.parse_args()
    plot(json.loads(args.texas.read_bytes()),json.loads(args.georgia.read_bytes()),args.out)
