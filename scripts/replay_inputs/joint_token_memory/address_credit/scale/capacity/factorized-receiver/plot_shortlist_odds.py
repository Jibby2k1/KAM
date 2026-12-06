"""Illustrate the exact event-loss and gradient law with the token conditionals fixed."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INSIDE="#187d73"
OUTSIDE="#a15334"
INK="#26394a"
BACKGROUND="#f7f8f4"


def plot(path):
    base=.46
    shift=np.linspace(-2.4,2.4,401)
    odds=np.exp(shift)
    unchanged=1-base
    normal=unchanged+base*odds
    predicted=base*odds/normal
    loss_in=-np.log(predicted)
    loss_out=-np.log(unchanged/normal)
    # A compact independent check of the derivatives used in the illustration.
    np.testing.assert_allclose(np.gradient(loss_in,shift)[1:-1],predicted[1:-1]-1,atol=5e-6,rtol=0)
    np.testing.assert_allclose(np.gradient(loss_out,shift)[1:-1],predicted[1:-1],atol=5e-6,rtol=0)
    fig,axes=plt.subplots(1,2,sharex=True,figsize=(10.8,5.0),facecolor=BACKGROUND)
    fig.subplots_adjust(left=.115,right=.96,bottom=.205,top=.735,wspace=.3)
    fig.text(.071,.925,"One odds shift has opposite effects on hits and misses",fontsize=18,
             color=INK,weight="bold")
    fig.text(.071,.852,"Worked example · initial shortlist mass 0.46 · conditional token probabilities fixed",
             fontsize=11,color="#4b6272")
    for ax,title,label,inside,outside in zip(axes,("Event loss","Gradient of event loss"),
            ("Negative log probability (nats)","Derivative by odds shift"),
            (loss_in,predicted-1),(loss_out,predicted),strict=True):
        ax.plot(shift,inside,color=INSIDE,linewidth=2.5,label="Target is in shortlist")
        ax.plot(shift,outside,color=OUTSIDE,linewidth=2.5,label="Target is outside shortlist")
        ax.axvline(0,color="#9aab9f",linestyle="--",linewidth=1)
        ax.axhline(0,color="#9aab9f",linewidth=.8)
        ax.set_title(title,loc="left",weight="bold",color=INK)
        ax.set_xlabel("Change in shortlist log odds",color=INK)
        ax.set_ylabel(label,color=INK)
        ax.set_facecolor(BACKGROUND)
        ax.grid(color="#e0e8e2",linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.53,.045),ncols=2,frameon=False)
    fig.savefig(path,dpi=163)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    plot(p.parse_args().output)
