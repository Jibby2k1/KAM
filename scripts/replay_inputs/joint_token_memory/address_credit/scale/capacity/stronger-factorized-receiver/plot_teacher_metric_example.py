"""Illustrate the difference between state variance and output-weighted variance."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG="#f7f8f4"
INK="#243a4b"
STATE="#a45131"
OUTPUT="#177c70"


def example(out):
    p=np.array([.45,.45,.05,.05])
    embedding=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    covariance=np.diag([1.,4.])
    centered=embedding-p@embedding
    metric=centered.T@np.diag(p)@centered
    lift=np.linalg.cholesky(metric)
    weighted=lift.T@covariance@lift
    np.testing.assert_allclose(np.diag(metric),[.9,.1])
    np.testing.assert_allclose(np.diag(weighted),[.9,.4])
    assert np.argmax(np.diag(covariance))!=np.argmax(np.diag(weighted))
    t=np.linspace(0,2*np.pi,180)
    shape=np.stack([np.cos(t),np.sin(t)],axis=-1)@np.linalg.cholesky(covariance).T
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4.9),facecolor=BG)
    fig.subplots_adjust(left=.11,right=.96,bottom=.16,top=.72,wspace=.31)
    fig.text(.064,.925,"The largest state change can have the smaller output effect",
             weight="bold",fontsize=17,color=INK)
    fig.text(.064,.842,"Two hidden directions and a four-token vocabulary",
             fontsize=10,color=INK)
    for ax,points,chart in ((a,shape,"Hidden-state residual"),
                            (b,shape@lift,"Probability-weighted logit residual")):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.axhline(0,color="#a7b6b1",lw=.7)
        ax.axvline(0,color="#a7b6b1",lw=.7)
        ax.fill(*points.T,color="#c7dedd",alpha=.52)
        ax.plot(*points.T,color=INK,lw=1.4)
        ax.set_title(chart,loc="left",fontsize=11,color=INK,weight="bold")
        ax.set(xlim=(-2.35,2.35),ylim=(-2.35,2.35),
               ylabel="Second direction")
        ax.set_aspect("equal")
        ax.set_xticks([-2,-1,0,1,2])
        ax.set_yticks([-2,-1,0,1,2])
        ax.tick_params(labelsize=8)
    a.plot([0,0],[-2,2],lw=3,color=STATE)
    b.plot([-.9**.5,.9**.5],[0,0],lw=3,color=OUTPUT)
    fig.text(.295,.089,"Plain PCA retains the vertical direction.",ha="center",color=STATE,fontsize=9)
    fig.text(.785,.089,"Weighted PCA retains the horizontal direction.",ha="center",color=OUTPUT,fontsize=9)
    fig.savefig(out,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    example(parser.parse_args().output)
