"""Render the acquisition and measured score fields of the English heads."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

COLORS={"affine":"#667789","silu":"#ad533b","quadratic":"#7952a0",
        "product":"#488566","key_dot":"#157a85"}
NAMES={"affine":"Affine","silu":"SiLU","quadratic":"Quadratic",
       "product":"Explicit product","key_dot":"Rule in key"}
INK="#142539"


def main(data,out):
    role=data["results"]["hotpot-unseen-train"]
    fits=list(role["fits"].values())
    ages=data["ages"]
    fig=plt.figure(figsize=(14,8.2))
    grid=fig.add_gridspec(2,3,top=.83,bottom=.125,left=.075,right=.98,hspace=.52,wspace=.33)
    curve=fig.add_subplot(grid[0,:2])
    parity=fig.add_subplot(grid[0,2])
    for name,color in COLORS.items():
        traces=np.array([[100*fit["arms"][name][str(age)]["full"]["strict"][0]
                          for age in ages] for fit in fits])
        curve.fill_between(range(len(ages)),traces.min(0),traces.max(0),color=color,alpha=.09)
        curve.plot(traces.mean(0),color=color,marker="o",ms=4,lw=1.8,label=NAMES[name])
    curve.set_title("Held families solved at each checkpoint",loc="left",weight="bold",fontsize=12)
    curve.set_xticks(range(len(ages)),ages)
    curve.set_xlabel("Training updates")
    curve.set_ylabel("Perfect across both orders (%)")
    curve.set_ylim(-3,105)
    curve.grid(axis="y",alpha=.2)
    curve.legend(frameon=False,loc="center right",fontsize=9)

    values=[np.mean([fit["arms"][name]["256"]["full"]["candidate_exchange_residual"][0]
                     for fit in fits]) for name in COLORS]
    y=list(range(len(values)))
    parity.barh(y,values,color=list(COLORS.values()),height=.63)
    parity.set_yticks(y,[NAMES[n] for n in COLORS])
    parity.invert_yaxis()
    parity.set_xlim(0,2)
    parity.set_xlabel("Score reflection residual")
    parity.set_title("Exchange article slots",loc="left",weight="bold",fontsize=12)
    parity.grid(axis="x",alpha=.2,zorder=-1)
    for i,value in enumerate(values):
        word="<.001" if value<.001 else f"{value:.2f}"
        parity.text(value+.03,i,word,va="center",color=INK,fontsize=8.5)

    for i,(head,step,title) in enumerate((("silu","4","SiLU · step 4"),("silu","256","SiLU · step 256"),
                                          ("key_dot","256","Rule in key · step 256"))):
        ax=fig.add_subplot(grid[1,i])
        field=np.array(fits[0]["arms"][head][step]["geometry"]["sample"])
        axis=np.linspace(-1.2,1.2,len(field))
        route=np.linspace(-2,2,len(field))
        field=field/np.sqrt(np.mean(field**2))
        ax.pcolormesh(route,axis,field,cmap="RdBu",norm=TwoSlopeNorm(0,-1.6,1.6),shading="auto",rasterized=True)
        ax.contour(route,axis,field,levels=[0],colors=INK,linewidths=1.1)
        for j in (-.8,.8):
            ax.axhline(j,color="white",alpha=.94,lw=1.1,ls="--")
        ax.set_title(title,loc="left",fontsize=12,weight="bold")
        ax.set_xlabel("Article evidence score")
        ax.set_ylabel("Keep / switch score")
        ax.set_xlim(-2,2)
        ax.set_ylim(-1.2,1.2)
        ax.set_yticks([-.8,0,.8])
        ax.spines[["top","right"]].set_visible(False)
    for ax in (curve,parity):
        ax.spines[["top","right"]].set_visible(False)
    fig.text(.075,.951,"The same evidence can be composed in the query or across query and key",
             fontsize=19.5,weight="bold",va="top",color=INK)
    fig.text(.075,.882,"512 held article pairs, eight paired fits. The supplied instruction takes values +0.8 and −0.8.",
             fontsize=11,color="#526277",va="top")
    fig.text(.075,.044,"Bottom panels show one fixed seed. Dashed lines mark the instructions seen in data. "
             "Blue and red favor opposite articles. Each field is scaled by its own RMS.",
             color="#526277",fontsize=9.2)
    for ext in ("png","pdf"):
        fig.savefig(out.with_suffix("."+ext),dpi=150,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("held",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    raw=args.held.read_bytes()
    main(json.loads(gzip.decompress(raw) if args.held.suffix==".gz" else raw),args.out)
