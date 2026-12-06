"""Subword likelihood, seed uncertainty, coefficient trajectories and PCA."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

COLORS={"short":"#718b7e","wide":"#ad7656","affine":"#756980","query":"#684e85","source":"#1b6e80","count":"#333f47"}


def load(path):
    return json.loads(path.read_text())


def draw(data,geom,out):
    fig,axs=plt.subplots(2,2,figsize=(11.6,7.2),layout="constrained")
    a,b,c,d=axs.reshape(-1)
    roles={"native":data["native"]["2048"],**data["transfer"]}
    titles=("Host-held web text","Books and essays","Federal Register")
    names=("short","wide","count","affine","query","source")
    for j,k in enumerate(names):
        y=[v["metrics"][k]["bits_per_byte"] if k!="count" else data["count"][r]["bits_per_byte"]
           for r,v in roles.items()]
        a.bar(np.arange(3)+.13*(j-2.5),y,width=.115,color=COLORS[k],label=k.capitalize())
    a.set(title="Final likelihood across all read policies",ylabel="Bits per scored UTF-8 byte",xticks=range(3),xticklabels=titles)
    a.legend(ncol=3,loc="upper center",frameon=False,fontsize=8)
    a.set_ylim(0,3)
    for j,(role,row) in enumerate(roles.items()):
        k=row["paired"]["source_over_query"]
        m=k["mean"]
        lo,hi=k["seed_and_group_ci"]
        b.plot([lo,hi],[j,j],color="#a7b7c2",lw=5,label="Seed + group sensitivity" if j==0 else None)
        lo,hi=k["ci"]
        b.errorbar(m,j,xerr=[[m-lo],[hi-m]],fmt="o",ms=4,color=COLORS["source"],capsize=3,
                   label="Paired group interval" if j==0 else None)
    b.set(title="Source context vs. query context",xlabel="NLL saved (nats per token)",yticks=range(3),yticklabels=titles,ylim=(3,-.5))
    b.axvline(0,color="#657581",lw=.8)
    b.legend(loc="lower right",frameon=False,fontsize=8)
    ages=("0","64","256","1024","2048")
    for k,f in data["fit"].items():
        seed,arm=k.split("/")
        if arm in ("query","source"):
            c.plot([f["fit"][t]["history_coefficient"] for t in ages],
                   color=COLORS[arm],ms=4,marker="o",alpha=.75,label=arm.capitalize() if seed=="220517" else None)
    c.set(title="Learned context coefficient",ylabel="Coefficient",xticks=range(5),xticklabels=("0","64","256","1,024","2,048"),xlabel="Optimizer steps")
    c.axhline(0,color="#657581",lw=.8)
    c.legend(frameon=False)
    p=np.asarray(geom["ages"]["2048"]["projection"])
    for i,(label,color) in enumerate((("Correct value","#1b6e80"),("Rival value","#ad7656"))):
        d.scatter(p[:,i,0],p[:,i,1],s=11,alpha=.4,label=label,color=color,edgecolors="none")
    d.set(title=f'Final source-prefix embeddings · {100*geom["pca_fraction"]:.0f}% variance shown',
          xlabel="First principal component",ylabel="Second principal component")
    d.legend(frameon=False,fontsize=8)
    for ax in axs.ravel():
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.16)
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","geometry","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    draw(load(a.data),load(a.geometry),a.output)
