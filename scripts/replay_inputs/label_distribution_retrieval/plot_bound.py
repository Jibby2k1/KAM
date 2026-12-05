"""Plot the exact signed correlation for uniform balanced and IID mixtures."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(out):
    p,d=np.meshgrid(np.linspace(0,1,201),np.linspace(0,1,201))
    margin=((4-d)*p-(1-d))/3
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.35),layout="constrained")
    ax,curves=axes
    color=ax.pcolormesh(p,d,margin,cmap="RdBu_r",vmin=-1,vmax=1,shading="auto")
    ax.contour(p,d,margin,levels=[0],colors="#17233c",linewidths=1.3)
    ax.set(title="Where an inverted reader can benefit",xlabel="Probability on the target row",
           ylabel="Fraction of independent labels")
    fig.colorbar(color,ax=ax,label="Expected signed signal, positive orientation")
    x=np.linspace(0,1,201)
    for rate,ink in ((0.,"#a24847"),(.125,"#527aab"),(1.,"#278474")):
        curves.plot(x,((4-rate)*x-(1-rate))/3,color=ink,lw=2,
                    label=f"{rate*100:g}% independent labels")
    curves.axhline(0,color="#adb9c7",ls=":",lw=1)
    curves.set(title="The sign changes at different route weights",xlabel="Probability on the target row",
               ylabel="Expected signed signal, positive orientation")
    curves.legend(frameon=False,fontsize=9)
    for ax in axes:
        ax.title.set_color("#182842")
        ax.title.set_fontweight("bold")
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Balanced labels can reward reading the wrong row",fontsize=19,
                 color="#182842",fontweight="bold")
    fig.savefig(out,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("figure",type=Path)
    draw(p.parse_args().figure)
