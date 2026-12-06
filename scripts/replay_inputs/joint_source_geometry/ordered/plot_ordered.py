"""Plot ordered-state contrasts and separate document and seed sensitivity."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt


def draw(d,sens,out):
    fig,axs=plt.subplots(1,3,figsize=(12.6,4.1),layout="constrained",sharey=True,sharex=True)
    roles=("wikitext","wiki","gutenberg","fedreg","fresh_book","fresh_fr")
    names=("WikiText test","Second WikiText","Earlier books","Earlier Federal Register","Later books","Later Federal Register")
    contrasts=("mean","control","detached")
    for a,arm,label in zip(axs,contrasts,("Uniform mean","Shuffled decay weights","Source-prefix stop-gradient"),strict=True):
        for i,k in enumerate(roles):
            name=f"recent_over_{arm}"
            row=d["cohorts"][k]["paired"][name]["all"]
            m=row["mean"]
            lo,hi=sens["cohorts"][k][name]["ci"]
            a.plot((lo,hi),(i,i),color="#aebcc5",lw=4,
                   label="Seed + document sensitivity" if i==0 and arm=="mean" else None)
            d0,d1=row["ci"]
            a.errorbar(m,i,xerr=[[m-d0],[d1-m]],color="#25677a",fmt="o",ms=4,capsize=3,
                       label="Paired document interval" if i==0 and arm=="mean" else None)
        a.axvline(0,color="#687582",lw=.8)
        a.axvline(.002,color="#ac5942",ls="--",lw=.8)
        a.set(title=label,yticks=range(6),ylim=(6.5,-.65))
        a.set_xticks((-.004,0.,.004,.008))
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.2)
    axs[0].set_yticklabels(names)
    axs[0].legend(loc="lower center",frameon=False,fontsize=8)
    fig.supxlabel("NLL saved by chronological decay (nats per byte)")
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","seeds","figure"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    draw(json.loads(a.data.read_text()),json.loads(a.seeds.read_text()),a.figure)
