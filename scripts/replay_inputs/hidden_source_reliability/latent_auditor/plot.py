"""Visualize auditor learning and whether the factual reader uses it."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from report import AGES


PAPER="#fcfbf7"
INK="#182738"
TEAL="#00736d"
BLUE="#42688d"
OCHRE="#a86436"
COLORS={"explicit":TEAL,"signed":OCHRE,"direct":BLUE}
NAMES={"explicit":"Explicit quality slot","signed":"Signed + tally","direct":"Matched GRU"}


def series(ax,x,rows,color,label):
    y=np.array([r["mean"] for r in rows])
    lo,hi=np.array([r["seed_95_interval"] for r in rows]).T
    ax.plot(x,y,"o-",lw=1.65,ms=4,c=color,label=label)
    ax.fill_between(x,lo,hi,color=color,alpha=.12)


def plot(data, frozen, conditioned, output):
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10.1,"text.color":INK,
                         "axes.labelcolor":INK,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.facecolor":PAPER,"figure.facecolor":PAPER,"savefig.facecolor":PAPER})
    fig,axes=plt.subplots(2,2,figsize=(12.2,8.05))
    fig.subplots_adjust(top=.795,bottom=.10,left=.085,right=.975,wspace=.34,hspace=.50)
    fig.text(.067,.956,"Learning whom to trust is its own problem",va="top",fontsize=21.8,weight="bold")
    fig.text(.067,.894,"Same report histories, matched readers, and an exact reference for hidden audit quality.",
             va="top",fontsize=10.3,color="#496370")
    a,b,c,d=axes.flat
    xx=np.arange(len(AGES))
    for arm,col in COLORS.items():
        curve=data["track"][arm]
        series(a,xx,[curve[z]["panels"]["paired"]["audit_brier"] for z in AGES],col,NAMES[arm])
        series(b,xx,[curve[z]["panels"]["paired"]["fact_regret"] for z in AGES],col,NAMES[arm])
    a.axhline(data["exact"]["paired"]["audit_brier"],c=INK,ls="--",lw=1,label="Exact oracle")
    for ax in (a,b):
        ax.set_xticks(xx,AGES)
        ax.set_xlabel("Saved checkpoint (optimizer update)")
        ax.legend(loc="best",frameon=False,fontsize=8.1)
    a.set_title("Identifying the hidden auditor",loc="left",pad=10,fontsize=11,weight="bold")
    a.set_ylabel("Audit Brier score at end of history")
    b.set_title("Predicting the next fact",loc="left",pad=10,fontsize=11,weight="bold")
    b.set_ylabel("Excess next-state loss (nats)")
    roles=("paired","separate","correlated")
    items=(("Exact oracle",INK,[data["exact"][r]["audit_brier"] for r in roles]),
           ("Learned quality head",TEAL,[frozen[r]["native"]["audit_brier"]["mean"] for r in roles]),
           ("Fitted counter",OCHRE,[frozen[r]["estimated_auditor_error_brier"]["mean"] for r in roles]))
    x=np.arange(len(roles))
    for j,(label,col,vals) in enumerate(items):
        c.bar(x+.23*(j-1),vals,color=col,width=.20,label=label,zorder=3)
    c.set_xticks(x,("Same event","Separate events","Copied errors"))
    c.set_ylabel("Terminal audit Brier score")
    c.set_ylim(0, .355)
    c.legend(loc="upper left",frameon=False,fontsize=8.1)
    c.set_title("Copied errors break the fitted counter",loc="left",pad=10,fontsize=11,weight="bold")

    outcome=conditioned["trajectory"]["paired"]["640"]["vs_counter"]
    erasure=conditioned["trajectory"]["paired"]["640"]["erase_cost"]
    cases=[frozen["paired"]["native_minus_patch"],outcome["signed"],erasure]
    tags=("Insert after\ntraining","Train with\nthe counter","Erase counter\nafter training")
    mid=np.asarray([r["mean"] for r in cases])*1000
    interval=np.asarray([r["seed_95_interval"] for r in cases]).T*1000
    d.bar(x,mid,color=[OCHRE,TEAL,BLUE],width=.52,zorder=3)
    d.errorbar(x,mid,yerr=(mid-interval[0],interval[1]-mid),fmt="none",c=INK,capsize=3,zorder=4)
    d.axhline(0,c="#8e9ca3",lw=.8)
    d.set_xticks(x,tags)
    d.set_ylabel("Factual gain from counter (millinats)")
    d.set_title("What the factual reader gains from the counter",loc="left",pad=10,fontsize=11,weight="bold")
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.23)
    fig.savefig(output,dpi=184)
    plt.close(fig)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("summary","frozen","conditioned","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    plot(*(json.loads(v.read_bytes()) for v in (a.summary,a.frozen,a.conditioned)),a.output)
