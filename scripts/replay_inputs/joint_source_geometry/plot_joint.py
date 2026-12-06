"""Show checkpoint score weights, source contexts and matched loss effects."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"source":"#236b82","query":"#925879","affine":"#b47837","short":"#647c49"}


def load(path):
    return json.loads(path.read_text())


def plot(d, geometry, out):
    fig, axs = plt.subplots(2, 2, figsize=(11.3,7.1), layout="constrained")
    a,b,c,e = axs.reshape(-1)
    xlabels = ("Initialization","32","256","1,024")
    for key,row in d["fit"].items():
        seed, mode = key.split("/")
        if mode in ("query","source"):
            series=[r["source_weight"] for t,r in sorted(row["trace"].items(),key=lambda z:int(z[0]))]
            a.plot(series,"o-",color=COLORS[mode],alpha=.72,ms=4,
                   label=mode.capitalize() if seed=="710831" else None)
    a.set(title="Learned coefficient on the cosine",yscale="linear",
          ylabel="Coefficient",xticks=range(4),xticklabels=xlabels)
    a.axhline(0,color="#6f8190",lw=.8)
    a.legend(frameon=False,loc="lower left")
    cases=("wikitext","wiki","gutenberg","fedreg")
    for y,k in enumerate(cases):
        c0=d["cohorts"][k]["paired"]["source_over_query"]["all"]
        m,(lo,hi)=c0["mean"],c0["ci"]
        b.errorbar(m,y,xerr=[[m-lo],[hi-m]],color=COLORS["source"],fmt="o",capsize=3)
    b.set(title="Source vs. matched query control",xlabel="Held NLL saved (nats/byte)",
          yticks=range(4),yticklabels=("WikiText test","Second WikiText","Books","Federal Register"))
    b.axvline(0,color="#6f8190",lw=.8)
    b.axvline(.002,color="#af6636",lw=.8,ls="--",label="Practical threshold")
    b.invert_yaxis()
    b.legend(frameon=False,loc="lower center")
    xy=np.asarray(geometry["checkpoints"]["1024"]["coordinates"])
    for j,(name,color) in enumerate((("Correct distant value","#236b82"),("Rival distant value","#ac5942"))):
        c.scatter(xy[:,j,0],xy[:,j,1],s=12,alpha=.35,c=color,label=name,edgecolors="none")
    c.set(title=f'Historical prefixes at 1,024 steps · {100*geometry["explained"]:.0f}% variance shown',
          xlabel="First principal component",ylabel="Second principal component")
    c.legend(frameon=False,loc="best",fontsize=8)
    for k, name, color in (("full","Full embedding space","#236b82"),("projection","PCA plane","#925879")):
        rows=[v["diagnostics"][k] for t,v in sorted(geometry["checkpoints"].items(),key=lambda z:int(z[0]))]
        e.plot([100*r["agreement"] for r in rows],"o-",color=color,label=name,ms=4)
        intervals=np.array([r["null_interval"] for r in rows])*100
        e.fill_between(range(4),intervals[:,0],intervals[:,1],color=color,alpha=.12)
    e.set(title="Neighbor agreement at matched emitted byte",ylabel="Agreement (%)",
          xticks=range(4),xticklabels=xlabels)
    e.legend(frameon=False,loc="best",fontsize=8)
    for ax in axs.reshape(-1):
        ax.spines[["right","top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.18)
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("result","geometry","output"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    plot(load(a.result),load(a.geometry),a.output)
