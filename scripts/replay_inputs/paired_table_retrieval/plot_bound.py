"""Render the exact two-field dot-softmax checkerboard construction."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(out):
    spread=np.linspace(0,4,201)
    a,b=np.meshgrid(spread,spread)
    values=np.tanh(a/2)*np.tanh(b/2)
    fig, (surface,curves)=plt.subplots(1,2,figsize=(10.6,4.4),layout="constrained")
    color=surface.pcolormesh(a,b,values,shading="auto",cmap="cividis",vmin=0,vmax=1)
    surface.contour(a,b,values,levels=(.25,.5,.75),colors="white",linewidths=.8,alpha=.75)
    surface.set(title="Both field matches set the margin",xlabel="Field A match weight",
                ylabel="Field B match weight",aspect="equal")
    fig.colorbar(color,ax=surface,label="Signed value margin")
    palette=("#536d8c","#429669","#b93157")
    for b,s in zip((0,1,3),palette,strict=True):
        curves.plot(spread,np.tanh(spread/2)*np.tanh(b/2),color=s,lw=2,
                    label=f"Field B match weight = {b}")
    curves.set(title="Zero weight on either field gives zero margin",xlabel="Field A match weight",
               ylabel="Signed value margin",ylim=(-.04,1))
    curves.legend(frameon=False,fontsize=9)
    curves.grid(axis="y",alpha=.18)
    curves.spines[["top","right"]].set_visible(False)
    for ax in (surface,curves):
        ax.title.set_color("#182842")
        ax.title.set_weight("bold")
    fig.suptitle("Additive dot scores can read a conjunction",ha="center",fontsize=21,
                 color="#182842",fontweight="bold")
    fig.savefig(out,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("figure",type=Path)
    draw(p.parse_args().figure)
