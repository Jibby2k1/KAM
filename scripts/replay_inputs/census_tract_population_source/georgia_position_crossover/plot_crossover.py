"""Draw within-county row geometry next to the original across-county display."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TEAL="#157a85"
GRAY="#596d84"
INK="#142539"


def plot(grade,original,out):
    result=grade["results"]
    prior=original["analysis"]["primary"]["k_target_minus_generic"]["by_printed_row"]
    labels=[str(i) for i in range(1,5)]
    x=np.arange(4)
    fig,(positions,contrast)=plt.subplots(1,2,figsize=(10.5,4.8),gridspec_kw={"width_ratios":[1.35,1]})
    fig.subplots_adjust(left=.09,right=.97,bottom=.22,top=.72,wspace=.41)
    positions.plot(x,[prior[key] for key in labels],color=GRAY,linestyle="--",marker="s",
                   lw=1.3,label="Different counties by row")
    positions.plot(x,result["adjusted_by_printed_position"],color=TEAL,lw=2.2,
                   marker="o",label="Same counties at every row")
    positions.axhline(0,color=GRAY,lw=.85)
    positions.set_xticks(x,labels)
    positions.set_xlabel("Printed target row")
    positions.set_ylabel("Adjusted third-order interaction (logits)")
    positions.set_title("Change the position of the same evidence",loc="left",weight="bold",fontsize=11)
    positions.legend(loc="best",frameon=False,fontsize=8.5)
    comparison=result["primary_first_minus_later_adjusted"]
    mean=comparison["mean_native_logits"]
    interval=comparison["paired_percentile_ci95"]
    extent=max(.5,1.25*max(abs(v) for v in [*interval,mean]))
    contrast.errorbar([mean],[0],xerr=[[mean-interval[0]],[interval[1]-mean]],fmt="o",capsize=5,color=TEAL)
    contrast.set_xlim(-extent,extent)
    contrast.set_ylim(-1,1)
    contrast.axvline(0,color=GRAY,lw=.85)
    contrast.set_yticks([])
    contrast.set_xlabel("Adjusted first row minus later-row mean (logits)")
    contrast.set_title("Paired difference across 24 counties",loc="left",weight="bold",fontsize=11)
    contrast.text(0,-.55,f"{mean:+.2f} [{interval[0]:+.2f}, {interval[1]:+.2f}]",ha="center",fontsize=10,color=INK)
    for panel in (positions,contrast):
        panel.spines[["top","right"]].set_visible(False)
    contrast.spines["left"].set_visible(False)
    fig.text(.06,.95,"What changes when a county’s evidence moves to the first row?",
             va="top",fontsize=16.5,weight="bold",color=INK)
    fig.text(.06,.84,"Same Georgia counties, query, answer options and fixed Llama reader in all four rotations.",
             fontsize=10,color=GRAY,va="top")
    fig.text(.06,.075,"The right panel resamples whole counties with all four positions. The darker curve tracks the within-county test.",
             fontsize=8.6,color=GRAY)
    for ext in ("png","pdf"):
        fig.savefig(out.with_suffix("."+ext),dpi=150,facecolor="white")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for arg in ("grade","original","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    plot(json.loads(args.grade.read_bytes()),json.loads(args.original.read_bytes()),args.output)
