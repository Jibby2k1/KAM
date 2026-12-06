"""Plot equal-exposure gains, native attrition, and label-dependent headroom."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt


def plot(p, output):
    fig, (gain, native) = plt.subplots(1,2,figsize=(10.4,3.9),layout="constrained",sharey=True)
    cases=("wiki","crec","book","fr")
    labels=("WikiText","Senate","Gutenberg","Federal Register")
    for i,case in enumerate(cases):
        panel=p["cohorts"][case]
        for j,(arm,title,color) in enumerate((
            ("source","Source-aware gate","#256c80"),("query","Query-only gate","#75598e"),
            ("oracle","Oracle with target byte","#aa553f"))):
            v=panel["mixed"][arm]
            x,(lo,hi)=v["mean"],v["ci"]
            gain.errorbar(x,i+.14*(j-1),xerr=[[x-lo],[hi-x]],fmt="o",ms=5,
                          capsize=3,color=color,label=title if i==0 else None)
        v=panel["native"]["source_over_utility"]
        x,(lo,hi)=v["mean"],v["ci"]
        native.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt="o",ms=5,capsize=3,color="#256c80")
    gain.set(yticks=range(4),yticklabels=labels,xlabel="NLL saved over fixed blend (nats/byte)",title="Equal clean and shifted exposure")
    native.set(xlabel="NLL saved over always-utility (nats/byte)",title="Native text only")
    native.axvline(-.002,color="#aa553f",ls="--",lw=1,label="Maximum allowed native cost")
    for axis in (gain,native):
        axis.set_ylim(4.2,-.55)
        axis.axvline(0,color="#607d88",lw=.8)
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="x",alpha=.18)
        axis.legend(loc="lower center",frameon=False,fontsize=8)
    fig.savefig(output,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("result",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(json.loads(a.result.read_text()),a.out)
