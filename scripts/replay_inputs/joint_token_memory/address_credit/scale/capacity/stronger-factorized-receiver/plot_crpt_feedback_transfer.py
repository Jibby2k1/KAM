"""Compare the same feedback budgets across the NASA and House report series."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

POLICIES=("observed","explore","one_probe","full_feedback")
LABELS=("Chosen block only","Chosen block with exploration","Chosen block and one probe",
        "All six blocks")


def plot(nasa,crpt,out):
    fig,ax=plt.subplots(figsize=(10,4.25),layout="constrained")
    for i,key in enumerate(POLICIES):
        for shift,label,color,r in (
            (-.12,"NASA audits","#606f88",nasa["comparisons"][f"{key}_vs_recent"]),
            (.12,"House committee reports","#067582",crpt["comparison"][f"{key} over recent"]),
        ):
            x=r["gain"]
            lo,hi=r["interval"]
            ax.errorbar(x,i+shift,xerr=[[x-lo],[hi-x]],fmt="o",color=color,capsize=4,
                        markersize=5,linewidth=1.5,label=(label if i==0 else None))
    ax.set_yticks(range(len(LABELS)),LABELS)
    ax.invert_yaxis()
    ax.set_title("Independent transfer of one-block feedback",loc="left",weight="bold")
    ax.set_xlabel("Gain over restoring the most recent block (nats/token)")
    ax.axvline(0,color="#777785",linewidth=1)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    fig.savefig(out,dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("nasa","crpt","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    plot(json.loads(a.nasa.read_text()),json.loads(a.crpt.read_text()),a.out)
