"""Show measured English prompt geometry and the scores learned on it."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from prepare import CELLS


ARM = ("affine", "silu", "shifted_odd", "cubic")
COLORS = ("#637386", "#1f8490", "#bd613f", "#7650a0")
LABELS = ("Affine", "Ordinary SiLU", "Shifted odd correction", "Cubic control")


def plot(data, destination):
    fig, axes = plt.subplots(1,3, figsize=(14,6), gridspec_kw={"width_ratios":[1.14, .82, 1.08]})
    fig.subplots_adjust(left=.06,right=.98,bottom=.23,top=.72,wspace=.35)
    panel = data["panels"]["hotpot-unseen-train"]
    embedding = panel["encoder_geometry"]
    coords = np.asarray(embedding["group_centered_centroids_2d"])
    polarity = CELLS.sum(1)%2 == 0
    xy, energy, run = axes
    for i, p in enumerate(coords):
        for j in range(i):
            changed = (CELLS[i]!=CELLS[j]).sum()
            if changed == 1:
                xy.plot([p[0],coords[j,0]],[p[1],coords[j,1]],color="#8994a1",lw=.8,alpha=.52,zorder=0)
    for answer,color in ((True,"#207e84"),(False,"#bf643d")):
        xy.scatter(*coords[polarity==answer].T, c=color, s=62, edgecolor="white", lw=1, zorder=2)
    for i,p in enumerate(coords):
        horizontal, vertical = (-23, 7) if CELLS[i,1] == 0 else (6,-13)
        xy.annotate("".join(map(str,CELLS[i])),p,xytext=(horizontal,vertical),textcoords="offset points",fontsize=8)
    xy.axhline(0,color="#7f8b99",alpha=.28,lw=1)
    xy.axvline(0,color="#7f8b99",alpha=.28,lw=1)
    xy.set_title("Eight English prompt states",loc="left",fontsize=13,weight="bold")
    retained = 100*embedding["projection_two_dimensional_centered_energy_fraction"]
    xy.set_xlabel("Principal axis 1")
    xy.set_ylabel("Principal axis 2")
    xy.margins(.19)
    xy.text(.01,-.25,f"Two axes show {retained:.1f}% of\nwithin-family embedding variance.",
            transform=xy.transAxes,va="top",fontsize=9,color="#425971")

    fractions = 100*np.asarray(embedding["nonconstant_energy_fractions"])
    energy.bar([1,2,3],fractions,bottom=0, color=["#9cbac4","#6192a5","#814e71"])
    for i,a in enumerate(fractions,1):
        energy.text(i,a+1.4,f"{a:.3f}%" if a<.1 else f"{a:.1f}%",ha="center",va="bottom",fontsize=10)
    energy.set_ylim(0,max(100,max(fractions)+9))
    energy.set_xticks([1,2,3],["One","Two","Three"])
    energy.set_xlabel("Number of cues in interaction")
    energy.set_ylabel("Embedding variation (%)")
    energy.set_title("Where the encoder varies",loc="left",fontsize=13,weight="bold")

    ages = data["ages"][1:]
    for arm,color,label in zip(ARM,COLORS,LABELS,strict=True):
        archive = [row for key,row in panel["lanes"]["joint_text"]["fits"].items() if key.endswith(":"+arm)]
        scores = np.asarray([[100*row[str(step)]["strict"] for step in ages] for row in archive])
        run.fill_between(np.log2(ages),scores.min(0),scores.max(0),color=color,alpha=.13)
        run.plot(np.log2(ages),scores.mean(0),color=color,marker="o",ms=3.5,lw=2,label=label)
    run.set_xticks([0,2,4,6,8],["1","4","16","64","256"])
    run.set_xlabel("Training updates, log scale")
    run.set_ylabel("All-eight accuracy (%)")
    run.set_title("What the heads learn",loc="left",fontsize=13,weight="bold")
    run.set_ylim(bottom=-1.5)
    upper = run.get_ylim()[1]
    run.set_ylim(top=max(6,upper))
    run.text(.50,.3,"All four curves overlap at zero",ha="center",transform=run.transAxes,fontsize=10,color="#425971")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    energy.grid(axis="y",alpha=.15)
    run.grid(axis="y",alpha=.18)

    fig.text(.06,.945,"From English prompts to learned retrieval scores",fontsize=21,weight="bold",va="top",color="#142539")
    fig.text(.06,.84,"512 held article pairs. Edges change one instruction. Hue identifies the target relative to the first state.",
             fontsize=11,va="top",color="#465971")
    legend=[Line2D([],[],color=color,lw=2,marker="o",label=name) for color,name in zip(COLORS,LABELS,strict=True)]
    fig.legend(handles=legend,ncol=4,loc="lower right",bbox_to_anchor=(.978,.07),frameon=False,fontsize=9)
    for extension in ("png","pdf"):
        fig.savefig(destination.with_suffix("."+extension),dpi=150,facecolor="white")



def readout_plot(data, destination):
    panel = data["panels"]["hotpot-unseen-train"]
    frozen = np.asarray(panel["encoder_geometry"]["original_dot"]["mean_score_by_surface"])
    names = ("Encoder dot", "Affine", "Ordinary SiLU", "Shifted odd", "Cubic control")
    ends = []
    for arm in ARM:
        rows = [item[str(data["ages"][-1])] for name,item in panel["lanes"]["joint_text"]["fits"].items()
                if name.endswith(":"+arm)]
        ends.append(np.asarray([row["mean_score_by_surface"] for row in rows]).mean(axis=0))
    values = np.stack((frozen,*ends),axis=0).T
    # Normalize colors per reader, while printing the original score units.
    scale = np.linalg.norm(values,axis=0)/np.sqrt(len(values))
    hue = values/np.maximum(scale,1e-12)
    fig,ax=plt.subplots(figsize=(9.2,6.4))
    fig.subplots_adjust(left=.21,right=.96,top=.79,bottom=.13)
    ax.imshow(hue,cmap="RdBu",aspect="auto",vmin=-1.8,vmax=1.8)
    ax.set_xticks(range(len(names)),names,fontsize=10)
    signs = 1-2*(CELLS.sum(1)%2)
    ax.set_yticks(range(8),[f"{''.join(map(str,cell))}    {'+' if sign>0 else '−'}"
                            for cell,sign in zip(CELLS,signs,strict=True)])
    ax.set_ylabel("Prompt state and target",fontsize=10)
    for i,j in np.ndindex(values.shape):
        value=values[i,j]
        shade="white" if abs(hue[i,j])>1.15 else "#202b35"
        ax.text(j,i,f"{value:+.4f}" if abs(value)>=.00005 else f"{value:+.1e}",ha="center",va="center",color=shade,fontsize=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.text(.08,.95,"How the heads score each English prompt state",fontsize=19,weight="bold",va="top",color="#142539")
    fig.text(.08,.86,"Signed mean candidate score at update 256 across 512 held pairs and eight fixed fits.",
             fontsize=10,va="top",color="#465971")
    fig.text(.08,.045,"The first state's target defines +. Colors scale within reader. Numbers retain the original score units.",
             fontsize=9,color="#465971")
    for extension in ("png","pdf"):
        fig.savefig(destination.with_suffix("."+extension),dpi=150,facecolor="white")


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("held",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--readout",type=Path)
    args=parser.parse_args()
    outcome=json.loads(args.held.read_bytes())
    plot(outcome,args.destination)
    if args.readout:
        readout_plot(outcome,args.readout)
