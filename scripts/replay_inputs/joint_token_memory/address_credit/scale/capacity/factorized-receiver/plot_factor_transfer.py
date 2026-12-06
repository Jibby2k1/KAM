"""Show held factorial gains and their probability components."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK="#25394b"
BG="#f7f8f4"
ROLES=(("web","FineWeb-Edu","#245d88"),("work","Work and Pensions reports","#a14f33"))
COMPS=(("membership vs global","Membership only"),("conditional vs global","Conditional only"),
       ("combined vs global","Combined vs global"),("combined vs wide","Combined vs wide lexical"))


def plot(data, out):
    fig,(ax,parts)=plt.subplots(1,2,figsize=(12.2,5.2),gridspec_kw={"width_ratios":[1.3,1]},
                               facecolor=BG)
    fig.subplots_adjust(left=.185,right=.96,bottom=.20,top=.74,wspace=.32)
    fig.text(.065,.927,"Separate calibration improves held next-token prediction",
             color=INK,fontsize=19,weight="bold")
    fig.text(.065,.854,"Frozen SmolLM2 · fixed cosine shortlist · 65,536 web and 12,288 report targets",
             color="#4b6172",fontsize=11)
    slots=np.arange(len(COMPS))[::-1]
    legend=[]
    for (r,title,c),delta in zip(ROLES,(.15,-.15),strict=True):
        values=data["roles"][r]["contrasts"]
        legend.append(Line2D([],[],marker="o",color=c,lw=1.4,label=title))
        for (comparison,_),y in zip(COMPS,slots+delta,strict=True):
            k=values[comparison]["nll"]
            ax.hlines(y,k["interval"][0]*1000,k["interval"][1]*1000,color=c,lw=2,zorder=3)
            ax.scatter(k["gain"]*1000,y,color=c,s=34,zorder=4)
    ax.axvline(0,color="#7d9293",lw=.9)
    ax.axvline(data["required_gain"]*1000,color="#a6b9b4",lw=1,linestyle="--")
    ax.set_yticks(slots,labels=[label for _,label in COMPS],color=INK)
    ax.set_xlabel("NLL gain (millinats/token)",color=INK)
    ax.set_title("Paired held improvements",loc="left",color=INK,weight="bold")
    ax.tick_params(axis="y",length=0,pad=6)
    x=np.arange(2)
    previous=np.zeros(2)
    for k,label,c in (("event","Shortlist probability","#a65532"),("conditional","Conditional token probability","#167d72")):
        y=np.array([data["roles"][r]["contrasts"]["combined vs global"][k]["gain"] for r,_,_ in ROLES])*1000
        parts.bar(x,y,bottom=previous,color=c,width=.60,label=label,zorder=3)
        for i,v in enumerate(y):
            parts.text(i,previous[i]+v/2,f"{v:.1f}",ha="center",va="center",color="white",
                       fontsize=10,weight="bold")
        previous+=y
    parts.set_xticks(x,labels=("Web","Reports"))
    parts.set_ylabel("NLL gain (millinats/token)",color=INK)
    parts.set_title("Contributions vs global",loc="left",color=INK,weight="bold")
    for a in (ax,parts):
        a.set_facecolor(BG)
        a.spines[["right","top"]].set_visible(False)
        a.grid(axis="y",color="#dce6e2",linewidth=.8)
        a.set_axisbelow(True)
    handles,labels=parts.get_legend_handles_labels()
    fig.legend(legend,[v.get_label() for v in legend],loc="lower center",bbox_to_anchor=(.34,.035),
               ncols=2,frameon=False)
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.77,.035),ncols=1,frameon=False)
    fig.savefig(out,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    plot(json.loads(a.input.read_text()),a.output)
