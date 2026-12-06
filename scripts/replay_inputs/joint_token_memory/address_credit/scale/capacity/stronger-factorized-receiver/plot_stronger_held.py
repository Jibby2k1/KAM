"""Visualize the matched held stronger-backbone comparisons and loss terms."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BG="#f7f8f4"
INK="#243a4b"
ROLES=(("web","FineWeb-Edu","#356b91"),("policy","GAO reports","#a45131"))


def render(data,out):
    fig,(a,b)=plt.subplots(1,2,figsize=(11.7,4.75),facecolor=BG,
                           gridspec_kw={"width_ratios":[1.22,.85]})
    fig.subplots_adjust(left=.17,right=.965,top=.71,bottom=.24,wspace=.39)
    fig.text(.06,.922,"Held transfer on the stronger backbone",weight="bold",fontsize=19,color=INK)
    fig.text(.06,.835,"Final SmolLM2-1.7B continuations · positive values favor the factorized receiver",
             fontsize=10,color=INK)
    for ax in (a,b):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dce8e3",lw=.8)
        ax.axvline(0,color="#8aa2a2",lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    comparisons=(("mixture","Matched mixture"),("native","Untouched short"),("lexical","Lexical only"))
    terms=(("event","Membership"),("conditional","Conditional"),("nll","Total"))
    for i,(role,_,color) in enumerate(ROLES):
        p=data["panels"][role]
        offset=(2*i-1)*.12
        for j,(c,name) in enumerate(comparisons):
            v=p["factorized_vs"][c]
            y=2-j+offset
            a.hlines(y,*[1000*q for q in v["interval"]],color=color,lw=1.7)
            a.scatter(1000*v["gain"],y,color=color,s=26)
        f,m=(p["arms"][k] for k in ("factorized","mixture"))
        for j,(name,label) in enumerate(terms):
            b.barh(2-j+offset,1000*(m[name]-f[name]),height=.19,color=color,alpha=.74)
    a.axvline(1000*data["minimum"],ls="--",color="#839492",lw=.8)
    a.set_yticks([2,1,0],labels=[label for _,label in comparisons])
    b.set_yticks([2,1,0],labels=[label for _,label in terms])
    a.set_title("Paired held likelihood gain",loc="left",weight="bold",color=INK,fontsize=11)
    b.set_title("Terms versus matched mixture",loc="left",weight="bold",color=INK,fontsize=11)
    for ax in (a,b):
        ax.set_xlabel("NLL gain (millinats/token)",fontsize=9,color=INK)
        ax.set_ylim(-.45,2.45)
    handles=[Line2D([],[],color=c,marker="o",label=t) for _,t,c in ROLES]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.045),ncols=2,frameon=False)
    fig.savefig(out,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    render(json.loads(a.summary.read_text()),a.output)
