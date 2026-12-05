"""Show held next-byte learning and matched older-cue effects."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PAPER = "#fcfbf7"
INK = "#172738"
COLORS = {"local6":"#8a7156","local16":"#515886","recurrent":"#006b66"}
LABELS = {"local6":"Six-token mixer","local16":"16-token mixer","recurrent":"Recurrent"}
ARCH = ("dot","kam","live_qk")
AGES = ("0","64","256","1024","4096")
ORDER = tuple(COLORS)


def plot_trajectory(ax, summary, counts):
    xs = np.arange(len(AGES))
    for front in ORDER:
        m = np.array([summary["endpoints"][f"{front}/dot"][age]["nll"]["by_seed"] for age in AGES])
        ax.plot(xs,m.mean(1),"o-",color=COLORS[front],mfc=PAPER,lw=2,ms=4.8)
        for j in range(m.shape[1]):
            ax.scatter(xs+(j-1)*.035,m[:,j],s=10,color=COLORS[front],alpha=.31)
    ax.axhline(counts["test_nll"],color="#879396",lw=1.,ls="--")
    ax.annotate("Validation-selected byte counts",(.02,counts["test_nll"]),(0,4),textcoords="offset points",
                color="#53636b",fontsize=8.6)
    ax.set_xticks(xs, ("0","64","256","1,024","4,096"))
    ax.set_ylabel("Held negative log likelihood (nats/byte)")
    ax.set_xlabel("Optimizer updates")


def plot_endpoints(ax, summary, counts):
    xs = np.arange(len(ARCH))
    for i, front in enumerate(ORDER):
        vals=np.array([summary["endpoints"][f"{front}/{arm}"]["4096"]["nll"]["by_seed"] for arm in ARCH])
        delta = vals-counts["test_nll"]
        offset = (i-1)*.20
        ax.bar(xs+offset,delta.mean(1),width=.17,color=COLORS[front],zorder=3)
        for j in range(vals.shape[1]):
            ax.scatter(xs+offset+(j-1)*.024,delta[:,j],s=8.,color=INK,alpha=.62,zorder=4)
    ax.axhline(0.,color="#879396",lw=1.,ls="--")
    ax.set_xticks(xs,("Widened dot","Identity KAM","SiLU Q/K KAM"))
    ax.set_ylabel("NLL above count model (nats/byte)")


def plot_cue(ax,summary):
    xs = np.arange(len(AGES))
    for symbol,metric,color in (("Recurrent","recurrent_cue_penalty",COLORS["recurrent"]),
                                 ("16-token mixer","local_cue_penalty",COLORS["local16"])):
        rows = np.array([summary["cue_effects"][f"dot/{age}"][metric]["by_seed"] for age in AGES])
        ax.plot(xs,rows.mean(1),"o-",label=symbol,color=color,mfc=PAPER,lw=2,ms=4.8)
        for j in range(rows.shape[1]):
            ax.scatter(xs+(j-1)*.036,rows[:,j],s=11,alpha=.32,color=color)
    ax.axhline(0.,color="#859599",lw=.8)
    ax.set_xticks(xs,("0","64","256","1,024","4,096"))
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Cue edit minus sham (nats/target byte)")


def plot_patch(ax,summary):
    stats=summary["cue_effects"]
    ages=("256","1024","4096")
    labels=("Restore clean state","Insert edited state")
    xs=np.arange(len(ages))
    for i,(metric,label,color) in enumerate(zip(("restore_minus_unpatched","remove_minus_unpatched"),labels,
                                                (COLORS["recurrent"],"#97703b"),strict=True)):
        offsets=xs+(.16 if i else -.16)
        vals=1e6*np.array([stats[f"dot/{age}"][metric]["by_seed"] for age in ages])
        ax.bar(offsets,vals.mean(1),width=.29,color=color,label=label,zorder=3)
        for j in range(vals.shape[1]):
            ax.scatter(offsets+(j-1)*.046,vals[:,j],s=10.,color=INK,alpha=.65,zorder=4)
    ax.axhline(0.,color="#859599",lw=.8)
    ax.set_xticks(xs,("256","1,024","4,096"))
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("State swap vs unpatched (µnats/target byte)")
    ax.legend(loc="best",ncol=2,frameon=False,fontsize=8.2,handlelength=1.1)


def render(summary,counts,destination):
    mpl.rcParams.update({
        "font.family":"DejaVu Sans","font.size":10,"text.color":INK,"axes.labelcolor":INK,
        "axes.edgecolor":"#98a5ae","axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
        "axes.facecolor":PAPER,"figure.facecolor":PAPER,"savefig.facecolor":PAPER,
        "xtick.color":INK,"ytick.color":INK,"grid.color":"#dce2df",
    })
    fig,axes=plt.subplots(2,2,figsize=(11.6,8.3))
    fig.text(.079,.956,"Does recurrent memory improve native byte prediction?",fontsize=22,
             fontweight="bold",ha="left",va="top")
    fig.text(.079,.902,"Article-bounded WikiText. Matched decoder fits, fixed examples and three paired seeds.",
             fontsize=10.2,color="#465b68",ha="left",va="top")
    fig.subplots_adjust(left=.099,right=.97,top=.824,bottom=.137,wspace=.28,hspace=.49)
    a,b,c,d=axes.flat
    for ax,title in ((a,"Held byte likelihood over training"),(b,"Final scores versus a short count model"),
                     (c,"Does editing the earlier word hurt?"),(d,"What changes when the state is swapped?")):
        ax.set_title(title,loc="left",pad=9,fontsize=11)
        ax.grid(axis="y",linewidth=.65)
    plot_trajectory(a,summary,counts)
    plot_endpoints(b,summary,counts)
    plot_cue(c,summary)
    plot_patch(d,summary)
    handles=[mpl.lines.Line2D([],[],color=COLORS[key],lw=2.3,label=LABELS[key]) for key in ORDER]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.035),ncol=3,frameon=False)
    fig.savefig(destination,dpi=185)
    plt.close(fig)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    parser.add_argument("count",type=Path)
    parser.add_argument("figure",type=Path)
    args=parser.parse_args()
    render(json.loads(args.summary.read_text()),json.loads(args.count.read_text()),args.figure)
