"""Visualize matched ordered-context gains and exact-key coverage."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(data, path):
    fig,(loss,coverage)=plt.subplots(1,2,figsize=(9.8,3.55),layout="constrained")
    colors={"wiki":"#216d83","book":"#995835","fr":"#765a8e"}
    names={"wiki":"Second WikiText","book":"Gutenberg","fr":"Federal Register"}
    widths=("4","8","16")
    for i,role in enumerate(colors):
        rows=[data["results"][w][role] for w in widths]
        x=np.arange(len(widths))
        c=colors[role]
        y=np.array([r["gain"]["mean"] for r in rows])
        ci=np.array([r["gain"]["ci"] for r in rows]).T
        loss.errorbar(x+.05*(i-1),y,yerr=[y-ci[0],ci[1]-y],color=c,marker="o",capsize=3,label=names[role])
        for style,field in (("-","ordered_coverage"),("--","pooled_coverage")):
            coverage.plot(x,[100*r[field] for r in rows],style+"o",color=c,ms=4,
                          label=("Ordered" if style=="-" else "Sorted") if i==0 else None)
    loss.set(title="Predictive value of order",ylabel="NLL saved over sorted bytes (nats/byte)")
    coverage.set(title="Exact-key coverage",ylabel="Targets with observed keys (%)",ylim=(0,105))
    coverage.legend(loc="upper right",frameon=False)
    loss.legend(loc="upper right",frameon=False)
    for ax in (loss,coverage):
        ax.set(xticks=range(3),xticklabels=widths,xlabel="Context width in bytes")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(path,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(json.loads(a.data.read_text()),a.output)
