"""Plot the two learned cue coefficients with and without ordinal training."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

AGES=(0,1,4,16,32,64,128)
COLOR=("#157a85","#ad533b")


def coefficients(lock):
    if lock["study"]!="kam-order-flexible-binding-v1":
        raise ValueError("Wrong fit lock")
    fields=[lock["fields"].index(name) for name in ("ordinal_match","ordinal_conflict")]
    rows=[row for key,row in lock["records"].items() if key.endswith(":flexible")]
    return np.array([[np.asarray(row[str(age)]["weight"])[fields] for age in AGES] for row in rows])


def plot(values, dest):
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.72,wspace=.22)
    for axes_cell,(name,weights) in zip(axes,values.items(),strict=True):
        for index,color in enumerate(COLOR):
            samples=weights[:,:,index]
            axes_cell.fill_between(range(len(AGES)),samples.min(0),samples.max(0),alpha=.16,color=color)
            axes_cell.plot(samples.mean(0),color=color,lw=2,marker="o",ms=4)
        axes_cell.set_xticks(range(len(AGES)),AGES)
        axes_cell.set_title(name,loc="left",weight="bold")
        axes_cell.set_xlabel("Training updates")
        axes_cell.axhline(0,color="#728097",lw=.8)
        axes_cell.spines[["top","right"]].set_visible(False)
        axes_cell.grid(axis="y",alpha=.16)
    axes[0].set_ylabel("Learned feature weight")
    fig.text(.08,.94,"Reference weights grow only with ordinal examples",
             va="top",weight="bold",fontsize=17,color="#142539")
    fig.text(.08,.84,"Same initialization, feature dictionary and updates in eight paired fits.",
             fontsize=10,va="top",color="#526277")
    legend=[Line2D([],[],color=color,marker="o",label=label) for color,label in
            zip(COLOR,("Evidence agrees with mapping","Evidence conflicts with mapping"),strict=True)]
    fig.legend(handles=legend,loc="lower left",bbox_to_anchor=(.075,.05),ncol=2,frameon=False,fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(dest.with_suffix("."+ext),dpi=150,facecolor="white")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    collect=sub.add_parser("collect",help="Extract the two reference weights from the locked fits")
    for name in ("ordinal_fit","local_fit","weight_data"):
        collect.add_argument(name,type=Path)
    draw=sub.add_parser("plot",help="Build the figure from the public coefficient traces")
    draw.add_argument("weight_data",type=Path)
    draw.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.mode=="collect":
        phases={"With ordinal examples":args.ordinal_fit,"Named clauses only":args.local_fit}
        values={name:coefficients(json.loads(path.read_bytes())).tolist() for name,path in phases.items()}
        args.weight_data.write_text(json.dumps({"ages":AGES,"weights":values},separators=(",",":"))+"\n")
    else:
        data=json.loads(args.weight_data.read_bytes())
        if tuple(data["ages"])!=AGES:
            raise ValueError("Checkpoint ages differ")
        plot({key:np.asarray(value) for key,value in data["weights"].items()},args.output)
