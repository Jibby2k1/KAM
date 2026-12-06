"""Show paired pretraining gains and their decoder and read components."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

WIDTHS = ("192", "288")
PARTS = (
    ("body","Decoder with memory bypassed","#176187"),
    ("lexical_read","Lexical read","#b26226"),
    ("geometric_read","Geometric read","#278063"),
)
REFERENCES = (
    ("dot","NLL-only dot"), ("sham","Age-shifted labels"), ("wider_lexical","Wider lexical")
)


def draw(data, destination):
    native=data["panels"]["native"]
    final=native["ages"][max(native["ages"],key=int)]["within"]
    times=native["optimizer_time"]
    fig, axes=plt.subplots(2,2,figsize=(9.1,6.2),layout="constrained",sharex="row",sharey="row")
    for column,width in enumerate(WIDTHS):
        ax=axes[0,column]
        ax.set_title(f"Width {width} · final exposure",fontweight="bold")
        ax.axvline(0,color="#858b96",linewidth=.8)
        for i,(key,label) in enumerate(REFERENCES):
            row=final[width]["contrasts"][key]
            total=0.
            for (name,desc,color), offset in zip(PARTS,(-.30,-.10,.10),strict=True):
                term=row[name]["mean"]*1000
                ax.hlines(i+offset,min(0,term),max(0,term),color=color,linewidth=2)
                ax.plot(term,i+offset,"o",color=color,markersize=3.5,label=desc if i==0 else None)
                total+=term
            x=row["likelihood"]
            np.testing.assert_allclose(total,x["mean"]*1000,rtol=0,atol=1e-8)
            lo,hi=np.asarray(x["source_seed_ci"])*1000
            ax.hlines(i+.30,lo,hi,color="#243741",linewidth=1.5)
            ax.plot(total,i+.30,"o",color="#243741",markersize=3.2,label="Intact gain" if i==0 else None)
        ax.set_yticks(range(len(REFERENCES)),[r[1] for r in REFERENCES])
        ax.set_ylim(len(REFERENCES)-.5,-.6)
        ax.set_xlabel("Loss saved (millinats/token)")
        ax.grid(axis="x",alpha=.16)
        ax.spines[["top","right"]].set_visible(False)

        ax=axes[1,column]
        ax.set_title(f"Width {width} · fixed optimizer time",fontweight="bold")
        ax.axhline(0,color="#858b96",linewidth=.8)
        palette=("#165b80","#ad4f25","#28775f")
        clocks=sorted((t for t,v in times.items() if "within" in v),key=int)
        for j,((key,label),color) in enumerate(zip(REFERENCES,palette,strict=True)):
            measures=[times[t]["within"][width]["contrasts"][key]["likelihood"] for t in clocks]
            if not measures:
                continue
            pos=np.asarray(list(map(int,clocks)),dtype=float)+(j-1)*.8
            values=np.asarray([v["mean"]*1000 for v in measures])
            lo,hi=np.asarray([v["source_seed_ci"] for v in measures]).T*1000
            ax.plot(pos,values,marker="o",markersize=4,color=color,label=label)
            ax.vlines(pos,lo,hi,color=color,alpha=.65)
        ax.set_xticks([int(t) for t in clocks],clocks)
        ax.set_xlabel("Synchronized optimizer time (seconds)")
        ax.grid(axis="y",alpha=.16)
        ax.spines[["top","right"]].set_visible(False)
    axes[1,0].set_ylabel("Loss saved (millinats/token)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=2,frameon=False,fontsize=9)
    if axes[1,0].get_legend_handles_labels()[0]:
        axes[1,0].legend(loc="best",frameon=False,fontsize=8)
    fig.savefig(destination,dpi=190,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    draw(json.loads(a.summary.read_text()),a.figure)
