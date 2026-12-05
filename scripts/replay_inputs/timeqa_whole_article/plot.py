"""Plot held coverage, address effects, and score displacement after swaps."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from binding_core import choose
from evaluate import changed_features, read


def points(root,out):
    d=np.load(root/"test.npz")
    seal=json.loads((root/"seal.json").read_text())
    w=np.array(seal["weights"])
    original,_=read(d,w,"joint")
    shifted,eligible=changed_features(d,False)
    after,_=read(d,w,"joint",shifted)
    truth=d["meta"][:,1]
    cutoff=seal["cutoffs"]["joint"]
    old,new=choose(original,cutoff),choose(after,cutoff)
    with out.open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["native_margin","swapped_margin","decision_changed"])
        for i in np.flatnonzero(eligible.repeat(2)):
            c=truth[i]
            writer.writerow([original[i,c]-original[i,1-c],after[i,c]-after[i,1-c],int(old[i]!=new[i])])


def draw(result_path,point_path,figure):
    result=json.loads(result_path.read_text())
    fig,(left,center,right)=plt.subplots(1,3,figsize=(13.8,4.55),layout="constrained")
    arms=["raw","year","joint","independent","oracle"]
    labels=["Frozen QA","Local years","Joint","Independent","Annotated addresses"]
    palette=["#58788D","#C2834B","#13796F","#7256A4","#8B9FAE"]
    for i,(arm,label,color) in enumerate(zip(arms,labels,palette)):
        groups=result["native"][arm]
        vals=[100*groups[key]["both_correct"]/groups[key]["pairs"] for key in ("all","enriched")]
        bars=left.bar(np.arange(2)+(i-2)*0.15,vals,.14,color=color,label=label)
        left.bar_label(bars,fmt="%.0f",padding=2,fontsize=8)
    left.set_xticks(range(2),["All held pairs","Repeated dated mentions"])
    left.set(ylabel="Both dates correct (%)",ylim=(0,108),title="Held pair recovery")
    left.legend(fontsize=7,loc="upper center",ncols=2,frameon=False)
    for i,(key,label) in enumerate([
        ("target","Swap annotated date cue"),
        ("sham","Swap non-annotated cues"),
        ("matched_target_minus_sham","Target minus sham, paired"),
    ]):
        rec=result["interventions"][key]
        if "joint_correct_native_minus_edit" in rec:
            rec=rec["joint_correct_native_minus_edit"]
        mean=100*rec["mean"]
        lo,hi=(100*x for x in rec["ci95"])
        center.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],marker="o",capsize=4,color="#13796F")
    center.axvline(0,color="#7B8695",linewidth=.8)
    center.set_yticks(np.arange(3),["Target swap","Sham swap","Target – sham"])
    center.invert_yaxis()
    center.set(xlabel="Drop in joint correctness (points)",title="Permuting date cues")
    with point_path.open() as f:
        records=list(csv.DictReader(f))
    for val,color,label in [("0","#8C9EAC","Same decision"),("1","#BC654B","Decision changed")]:
        rows=[r for r in records if r["decision_changed"]==val]
        right.scatter([float(r["native_margin"]) for r in rows],
                      [float(r["swapped_margin"]) for r in rows],s=17,color=color,alpha=.68,label=label)
    mn=min(right.get_xlim()[0],right.get_ylim()[0])
    mx=max(right.get_xlim()[1],right.get_ylim()[1])
    right.plot([mn,mx],[mn,mx],color="#86929B",lw=1,ls=":")
    cutoff=result["fit"]["cutoffs"]["joint"]
    if cutoff is not None:
        for threshold in (-cutoff,cutoff):
            right.axvline(threshold,color="#A3ABB4",ls="--",lw=.75)
            right.axhline(threshold,color="#A3ABB4",ls="--",lw=.75)
    right.set(xlabel="Native margin for the correct value",ylabel="Margin after date swap",
              title="Which reads change?")
    right.legend(frameon=False,fontsize=8)
    for ax in (left,center,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(figure,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path)
    p.add_argument("points",type=Path)
    p.add_argument("figure",type=Path)
    p.add_argument("--export-from",type=Path)
    a=p.parse_args()
    if a.export_from:
        points(a.export_from,a.points)
    draw(a.result,a.points,a.figure)
