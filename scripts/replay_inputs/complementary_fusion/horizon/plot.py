"""Show a context horizon sweep with identical prediction targets."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(report,out):
    horizons=["1024","4096","8192"]
    x=np.arange(3)
    rows=[report["widths"][k] for k in horizons]
    fig,(a,b)=plt.subplots(1,2,figsize=(10.9,5.10),layout="constrained")
    for k,name,c in (("cropped","Cropped decoder","#94a5af"),("adaptive","Adaptive lexical","#5d718c"),
                    ("fusion","Dot and lexical","#147b79"),("full","Full context","#a4593e")):
        a.plot(x,[r["ppl"][k] for r in rows],label=name,color=c,marker="o",linewidth=2.2)
    a.set(title="Next-token perplexity",ylabel="Perplexity",ylim=(6.6,12.8))
    a.legend(frameon=False,fontsize=9,loc="upper left",bbox_to_anchor=(0,-.23),ncols=2)
    for k,name,c in (("dot_hit","Dot found the correct token","#147b79"),
                    ("lex_hit","Lexical found the correct token","#5d718c"),
                    ("reached_beyond_1k","Correct dot hit beyond 1K","#a4593e"),
                    ("extended_only_vs_lex","Beyond-1K dot hit with lexical miss","#ad832d")):
        b.plot(x,[r["mean"][k]*100 for r in rows],label=name,color=c,marker="o",linewidth=2.2)
    b.set(title="Which correct values the bank contains",ylabel="Share of all positions (%)",ylim=(-2,80))
    b.legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(0,-.23))
    for ax in (a,b):
        ax.set_xticks(x,["1K","4K","8K"])
        ax.set_xlabel("Accessible context (tokens)")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle("The same target tokens with more causal history",fontsize=17,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(json.loads(a.summary.read_text()),a.out)
