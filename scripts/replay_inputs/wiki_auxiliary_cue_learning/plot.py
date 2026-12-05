"""Show held cue response, training contrast, and direct state interventions."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PAPER="#fcfbf7"
INK="#182738"
COLORS={"intact":"#00736d","erased":"#8e6637","ordinary":"#5e657e"}
AGES=("0","64","256","1024","4096")
X=np.arange(len(AGES))


def mean_track(ax,rows,color,label,markers=True):
    vals=np.asarray([r["by_seed"] for r in rows])
    x=np.arange(len(rows))
    ax.plot(x,vals.mean(1),"o-",color=color,lw=2,mfc=PAPER,ms=4.6,label=label)
    if markers:
        for s,line in enumerate(vals.T):
            ax.scatter(x+(s-1)*.045,line,s=10,color=color,alpha=.32,zorder=3)


def trajectory(ax,s):
    for mode,label in (("ordinary","Ordinary loss"),("erased","Cue erased in training"),("intact","Cue visible in training")):
        key=f"recurrent/{mode}/dot"
        rows=[s["cells"][key][z]["cue"]["fresh"]["cue_penalty"] for z in AGES]
        mean_track(ax,rows,COLORS[mode],label)
    ax.set_xticks(X,("0","64","256","1,024","4,096"))
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Cue edit minus sham (nats/target byte)")
    ax.legend(loc="best",frameon=False,fontsize=8.6)
    ax.axhline(0,color="#859599",lw=.7)


def intervention_interaction(ax,s):
    key="interaction_recurrent_minus_local6"
    seq=[s["contrasts"][f"dot/{z}/fresh"][key] for z in AGES]
    mean_track(ax,seq,COLORS["intact"],"Recurrent effect beyond local")
    m=np.array([row["mean"] for row in seq])
    se=np.array([row["seed_95_interval"] for row in seq])
    ax.errorbar(X,m,yerr=(m-se[:,0],se[:,1]-m),fmt="none",color=COLORS["intact"],capsize=3,lw=.8)
    ax.axhline(0,color="#859599",lw=.7)
    ax.axhline(.003,color="#916b4c",lw=.8,ls="--",label="Registered mean threshold")
    ax.set_xticks(X,("0","64","256","1,024","4,096"))
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Cue response interaction (nats/byte)")
    ax.legend(loc="best",frameon=False,fontsize=8.6)


def swaps(ax,s):
    labels=("Restore clean state","Insert altered state")
    series=("restoration","removal")
    e=s["cells"]["recurrent/intact/dot"]
    use=("256","1024","4096")
    rows=np.asarray([[e[z]["cue"]["fresh"]["state_exchange"][k]["by_seed"] for z in use] for k in series])*1e6
    xpos=np.arange(len(use))
    for i,(color,title) in enumerate(zip((COLORS["intact"],COLORS["erased"]),labels,strict=True)):
        xs=xpos+(i-.5)*.28
        ax.bar(xs,rows[i].mean(1),width=.245,color=color,label=title,zorder=3)
        for k,line in enumerate(rows[i].T):
            ax.scatter(xs+(k-1)*.046,line,color=INK,alpha=.7,s=9,zorder=4)
    ax.axhline(0,color="#859599",lw=.7)
    ax.set_xticks(xpos,("256","1,024","4,096"))
    ax.set_xlabel("Optimizer updates")
    ax.set_ylabel("Swap vs unpatched (µnats/target byte)")
    ax.legend(loc="best",frameon=False,fontsize=8.6)


def endpoint(ax,s,c):
    ref=c["roles"]["fresh"]["views"]
    values=[]
    for m in ("ordinary","erased","intact"):
        row=s["cells"][f"recurrent/{m}/dot"]["4096"]["cue"]["fresh"]["word_bytes"]
        values.append([row[k]["mean"] for k in ("clean","cue","sham")])
    values.append([ref[k]["cache_nll"] for k in ("clean","cue","sham")])
    values=np.array(values)
    x=np.arange(4)
    for j,(label,col) in enumerate(zip(("Clean","Older cue edited","Matched sham"),
                                      ("#587488","#a66b39","#0c766c"),strict=True)):
        ax.bar(x+(j-1)*.235,values[:,j],width=.2,color=col,label=label,zorder=3)
    ax.set_xticks(x,("Ordinary","Cue erased","Cue visible","Word cache"))
    ax.set_ylabel("Held word loss (nats/target byte)")
    ax.legend(loc="upper left",ncol=3,frameon=False,fontsize=7.8,handlelength=1.1,columnspacing=.8)
    ax.set_ylim(0,max(ax.get_ylim()[1]*1.09,2.3))


def plot(s,cache,output):
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,"axes.labelcolor":INK,
        "axes.edgecolor":"#98a5ae","axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
        "axes.facecolor":PAPER,"figure.facecolor":PAPER,"savefig.facecolor":PAPER,
        "xtick.color":INK,"ytick.color":INK,"grid.color":"#dce2df"})
    fig,axes=plt.subplots(2,2,figsize=(11.55,8.2))
    fig.text(.079,.951,"Does emphasizing older words teach the GRU to retain them?",fontsize=20.4,
             fontweight="bold",ha="left",va="top")
    fig.text(.079,.897,"Same natural targets and model budgets. Fresh WikiText articles kept separate from training.",
             fontsize=10.4,color="#496370",ha="left",va="top")
    fig.subplots_adjust(left=.101,right=.969,top=.815,bottom=.104,wspace=.31,hspace=.50)
    a,b,c,d=axes.flat
    for ax,title in ((a,"How much does editing the older word hurt?"),(b,"What survives the matched training controls?"),
                  (c,"Does the trained state carry the effect?"),(d,"Held word loss and the explicit cache")):
        ax.set_title(title,loc="left",pad=9,fontsize=10.7)
        ax.grid(axis="y",linewidth=.6)
    trajectory(a,s)
    intervention_interaction(b,s)
    swaps(c,s)
    endpoint(d,s,cache)
    fig.savefig(output,dpi=184)
    plt.close(fig)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("summary","cache","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    plot(json.loads(args.summary.read_text()),json.loads(args.cache.read_text()),args.output)
