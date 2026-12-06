"""Visualize likelihood, age support and controlled loss changes."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CORPORA=("debates","books")
MODELS=("distil","neo")
COLORS=("#275d8d","#b8794a")


def er(ax,x,tab,color,label=None,marker="o"):
    y=np.array([v["gain"] for v in tab])*1000
    ci=np.array([v["ci95"] for v in tab]).T*1000
    ax.errorbar(x,y,yerr=np.abs(ci-y),fmt=marker,capsize=3,color=color,label=label)


def plot(data,native,out):
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.5),layout="constrained")
    fixed,context,support,edit=axes.ravel()
    x=np.arange(4)
    for i,(corpus,kind) in enumerate(zip(CORPORA,("Debates","Books"))):
        for j,(model,color) in enumerate(zip(MODELS,COLORS)):
            r=data["summary"][model][corpus]
            k=2*i+j
            er(fixed,[k-.13],[r["against_local"]["full24"]],color,marker="o")
            er(fixed,[k+.13],[r["against_local"]["split18_6"]],color,marker="^")
            ordered=native["model"][model][corpus]
            er(context,[k-.13],[ordered["native512_vs_native128"]],color,marker="o")
            er(context,[k+.13],[ordered["long_with_full_vs_native512"]],color,marker="^")
            a=r["pairwise"]["distant_removal"]
            d=r["pairwise"]["matched_decoy"]
            if a["targets"]:
                er(edit,[k-.13],[a],color,marker="o")
                er(edit,[k+.13],[d],color,marker="^")
        s=data["summary"]["distil"][corpus]["support"]
        n=data["summary"]["distil"][corpus]["against_local"]["full24"]["targets"]
        rates=[s[key]*100/n for key in ("local","full","outside512","outside512_only_v_local")]
        support.bar(x+(i-.5)*.33,rates,width=.30,color=COLORS[i],label=kind)
    fixed.axhline(1,color=".4",ls=":",lw=.85)
    for ax in (fixed,context,edit):
        ax.axhline(0,color=".6",lw=.8)
        ax.set(xticks=x,xticklabels=("Distil D","Neo D","Distil B","Neo B"))
    for ax in axes.ravel():
        ax.grid(axis="y",color=".91",lw=.5)
        ax.spines[["top","right"]].set_visible(False)
    fixed.set(title="Fixed 128-token input with a larger bank",ylabel="Gain vs. local cache (millinats/token)")
    fixed.plot([],[],"o",color=".35",label="Full bank")
    fixed.plot([],[],"^",color=".35",label="18 local + 6 distant")
    fixed.legend(frameon=False,ncols=2,loc="best")
    context.set(title="Native longer input and extra memory",ylabel="Paired gain (millinats/token)")
    context.plot([],[],"o",color=".35",label="512 vs. 128 input")
    context.plot([],[],"^",color=".35",label="Cache with 512 input vs. 512 alone")
    context.legend(frameon=False,ncols=2,loc="best",fontsize=8)
    support.set(xticks=x,xticklabels=("Local","2,048","Beyond 512","Beyond 512, local miss"),
                title="Does the bank contain the correct token?",ylabel="Targets with support (%)")
    support.tick_params(axis="x",rotation=9)
    support.legend(frameon=False,ncols=2)
    edit.set(title="Removing correct distant values",ylabel="Cost (millinats/edited token)")
    edit.plot([],[],"o",color=".35",label="Correct values edited")
    edit.plot([],[],"^",color=".35",label="Matched decoy edit")
    edit.legend(frameon=False,ncols=2,loc="best")
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("native")
    p.add_argument("out")
    a=p.parse_args()
    with open(a.results) as f, open(a.native) as n:
        plot(json.load(f),json.load(n),a.out)
