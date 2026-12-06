"""Worked three-token illustration of logit-step overshoot."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG="#f7f8f4"
INK="#243a4b"


def plot(path):
    native=np.array([.5,.3,.2])
    direction=np.array([0.,2.,4.])
    truth=1
    alpha=np.linspace(0,1,251)
    logits=np.log(native)[None,:]+alpha[:,None]*direction[None,:]
    log_partition=np.log(np.exp(logits).sum(-1))
    linear=alpha*(native@direction-direction[truth])
    remainder=log_partition-alpha*(native@direction)
    observed=log_partition-alpha*direction[truth]
    np.testing.assert_allclose(observed,linear+remainder,rtol=0,atol=2e-15)
    assert remainder.min()>=-2e-15
    optimum=np.log(2.5)/4
    extremum=np.log(np.sum(native*np.exp(optimum*direction)))-optimum*direction[truth]
    assert extremum<0 and observed[-1]>0
    fig,ax=plt.subplots(figsize=(10.5,4.65),facecolor=BG)
    fig.subplots_adjust(left=.10,right=.97,bottom=.21,top=.71)
    fig.text(.068,.92,"A helpful direction can overshoot",fontsize=18,weight="bold",color=INK)
    fig.text(.068,.837,"Three-token worked example · correct token starts with probability 0.30",fontsize=10,color=INK)
    ax.set_facecolor(BG)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#dce8e3")
    ax.set_axisbelow(True)
    ax.axhline(0,color="#8aa2a2",lw=.9)
    for label,value,color,width in (
        ("Actual loss change",observed,INK,2.6),
        ("First-order term",linear,"#177c70",1.9),
        ("Curvature remainder",remainder,"#a45131",1.9),
    ):
        ax.plot(alpha,value,label=label,color=color,lw=width)
    ax.scatter([optimum,1],[extremum,observed[-1]],color=INK,s=25,zorder=3)
    ax.annotate("Best scale is about 0.23",(optimum,extremum),xytext=(.32,-.34),color=INK,
                arrowprops=dict(arrowstyle="-",color=INK,lw=.7),fontsize=9)
    ax.set(xlabel="Scale of the logit update",ylabel="Change in loss (nats)",xlim=(0,1.015))
    ax.legend(loc="upper left",frameon=False,fontsize=9)
    fig.savefig(path,dpi=155)
    plt.close(fig)
    print(round(optimum,7),round(extremum,7),round(observed[-1],7),
          round(linear[-1],7),round(remainder[-1],7))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure",type=Path)
    plot(p.parse_args().figure)
