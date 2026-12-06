"""Show paired joint-training effects and ordinary-loss development curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

COLORS={"factorized":"#177c70","mixture":"#9f5438"}
ROLES=(("web","Fresh web","#245d88"),("policy","Energy reports","#a45131"))
WIDTHS=("192","288")
METRICS=(("nll","Ordinary NLL"),("membership","Membership"),("conditional","Conditional token"))
STEPS=(0,128,512,1024,2048)
BACKGROUND="#f7f8f4"
INK="#243a4b"


def style(ax):
    ax.set_facecolor(BACKGROUND)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#dce8e3",linewidth=.8)
    ax.axhline(0,color="#879a97",linewidth=.8)
    ax.set_axisbelow(True)


def held(data,output):
    fig,axs=plt.subplots(1,2,sharex=True,sharey=True,figsize=(11.6,5.25),facecolor=BACKGROUND)
    fig.subplots_adjust(left=.18,right=.965,top=.735,bottom=.205,wspace=.18)
    fig.text(.071,.927,"Does the receiver advantage survive joint training?",fontsize=19,color=INK,weight="bold")
    fig.text(.071,.854,"Matched body, selector, parameter counts and token exposure · three paired seeds",
             fontsize=11,color="#455f70")
    handles=[]
    for pane,(ax,w) in enumerate(zip(axs,WIDTHS,strict=True)):
        style(ax)
        ax.axvline(0,color="#879a97",linewidth=.8)
        threshold=data["minimum_gain"]*1000
        ax.axvline(threshold,color="#a7b9b2",linewidth=1,ls="--")
        ax.set_ylim(-.52,2.52)
        ax.set_yticks([2,1,0],labels=[caption for _,caption in METRICS],color=INK)
        ax.set_title(f"Width {w}",color=INK,loc="left",weight="bold")
        ax.set_xlabel("Factorized vs matched mixture (millinats/token)",fontsize=10,color=INK)
        ax.tick_params(axis="y",length=0,pad=5)
        for (role,title,color),offset in zip(ROLES,(.15,-.15),strict=True):
            stats=data["panels"][role][w]["contrasts"]["factorized vs mixture"]
            if pane==0:
                handles.append(Line2D([],[],marker="o",color=color,lw=1.5,label=title))
            for (metric,_),y in zip(METRICS,np.array([2,1,0])+offset,strict=True):
                row=stats[metric]
                ax.hlines(y,row["interval"][0]*1000,row["interval"][1]*1000,color=color,lw=2,zorder=3)
                ax.scatter(row["gain"]*1000,y,s=34,color=color,zorder=4)
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.53,.045),ncols=2,frameon=False)
    fig.savefig(output,dpi=161)
    plt.close(fig)


def trace(data,output):
    fig,axs=plt.subplots(1,2,sharey=True,figsize=(11.6,5.25),facecolor=BACKGROUND)
    fig.subplots_adjust(left=.11,right=.965,top=.74,bottom=.215,wspace=.19)
    fig.text(.071,.927,"Ordinary prediction loss across continuation",fontsize=19,color=INK,weight="bold")
    fig.text(.071,.854,"Fixed archived validation text · change from the shared starting checkpoint",
             fontsize=11,color="#455f70")
    x=np.arange(len(STEPS))
    for ax,w in zip(axs,WIDTHS,strict=True):
        style(ax)
        for mode,color in COLORS.items():
            values=np.asarray(data[w][mode],dtype=float)
            assert values.shape==(3,len(STEPS))
            gains=(values[:,:1]-values)*1000
            ax.fill_between(x,gains.min(axis=0),gains.max(axis=0),color=color,alpha=.12)
            ax.plot(x,gains.mean(axis=0),color=color,linewidth=2,marker="o",markersize=4)
        ax.set_title(f"Width {w}",color=INK,loc="left",weight="bold")
        ax.set_xticks(x,labels=[str(s) for s in STEPS])
        ax.set_xlabel("Training step (equal checkpoint spacing)",color=INK)
    axs[0].set_ylabel("Validation NLL gain (millinats/token)",color=INK)
    handles=[Line2D([],[],marker="o",color=c,label=l) for c,l in
             zip(COLORS.values(),("Factorized","Global mixture"),strict=True)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.53,.045),ncols=2,frameon=False)
    fig.savefig(output,dpi=161)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("held","trace"))
    p.add_argument("values",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    {"held":held,"trace":trace}[a.kind](json.loads(a.values.read_text()),a.output)
