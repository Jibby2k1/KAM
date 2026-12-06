"""Render matched learning curves, frozen transfer and geometry figures."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NAMES=dict(short="Short dot",wide="Wide dot",local="Local cache",fixed="Fixed distant cache",
           affine="Affine gate",product="Product gate")
COLORS=dict(short="#53657a",wide="#b85f45",local="#5a9fa0",fixed="#224f76",affine="#958132",product="#792e67")
STRATA_COLORS=("#627484","#247c83","#b64e2d","#6d3a72")


def clean(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.22)
    ax.set_axisbelow(True)


def main(result,transfer,images):
    fig,axes=plt.subplots(1,3,figsize=(14.2,4.2),layout="constrained")
    for mode,rows in result["dev"].items():
        x=np.array([r["targets"] for _,r in sorted(rows.items(),key=lambda item:int(item[0]))])
        traces=np.array([r["nll"] for _,r in sorted(rows.items(),key=lambda item:int(item[0]))])
        axes[0].plot(x,traces.mean(1),"-o",color=COLORS[mode],label=NAMES[mode],markersize=4)
        axes[0].fill_between(x,traces.min(1),traces.max(1),color=COLORS[mode],alpha=.13)
    axes[0].set_xscale("symlog",linthresh=33000)
    axes[0].set_xticks([0,32768,262144,1048576],["0","33k","262k","1.05M"])
    axes[0].set(title="Validation likelihood while training",xlabel="Identical predicted bytes per fit",ylabel="NLL (nats/byte)")
    axes[0].legend(frameon=False,fontsize=8,loc="best")
    cells={"WikiText":result["comparisons"],"U.S. Senate":transfer["results"]["crec"]["comparison"],
           "Books":transfer["results"]["book"]["comparison"]}
    offsets=[-.24,0,.24]
    comparisons=(("fixed_over_local","Distant allocation vs local"),("product_over_fixed","Product vs fixed distant"),
                 ("product_over_affine","Product vs affine"))
    for k,(pair,title) in enumerate(comparisons):
        for j,(source,q) in enumerate(cells.items()):
            a=q[pair]["all"]
            lo,hi=a["doc_ci95"]
            axes[1].errorbar(a["mean"],k+offsets[j],xerr=[[a["mean"]-lo],[hi-a["mean"]]],fmt="o",capsize=3,
                             markersize=5,color=STRATA_COLORS[j],label=source if k==0 else None)
    axes[1].set_yticks(range(3),[s for _,s in comparisons])
    axes[1].axvline(0,color="#61717e",lw=.8)
    axes[1].invert_yaxis()
    axes[1].set(title="Held likelihood contrasts",xlabel="NLL saved (nats/byte)")
    axes[1].legend(frameon=False,fontsize=8,loc="lower right")
    for k,mode in enumerate(("fixed","affine","product")):
        for j,(_,source) in enumerate(cells.items()):
            selected=(result["scores"][mode]["paired_edit"] if j==0 else
                      transfer["results"][["crec","book"][j-1]]["edit"][mode])
            a=selected["removed"]
            lo,hi=a["doc_ci95"]
            axes[2].errorbar(a["mean"],k+offsets[j],xerr=[[a["mean"]-lo],[hi-a["mean"]]],fmt="o",capsize=3,
                             markersize=5,color=STRATA_COLORS[j])
    axes[2].set_yticks(range(3),[NAMES[m] for m in ("fixed","affine","product")])
    axes[2].invert_yaxis()
    axes[2].set(title="Removing matched distant answer mass",xlabel="NLL cost on paired edit targets")
    for ax in axes:
        clean(ax)
    fig.savefig(images/"native-pretraining.png",dpi=190)
    plt.close(fig)


def geometry(reports,images):
    fig,axes=plt.subplots(1,3,figsize=(13.7,4.0),layout="constrained")
    first=reports[0]
    label=np.array(first["projected_labels"])
    x=np.array([0,32,256,1024])
    for mode in ("fixed","affine","product"):
        rows=[np.array([q["rows"][mode][str(age)]["gate_average"] for age in x]) for q in reports]
        axes[0].plot(x,np.mean(rows,axis=0),"-o",color=COLORS[mode],label=NAMES[mode],markersize=4)
        axes[0].fill_between(x,np.min(rows,axis=0),np.max(rows,axis=0),color=COLORS[mode],alpha=.15)
    axes[0].set_xscale("symlog",linthresh=32)
    axes[0].set_xticks(x,x)
    axes[0].set(title="Memory weight over training",xlabel="Optimizer steps",ylabel="Mean assigned memory weight")
    axes[0].legend(frameon=False,fontsize=8)
    for k,(name,c) in enumerate(zip(first["labels"],STRATA_COLORS,strict=True)):
        view=np.array(first["rows"]["product"]["1024"]["projected"])
        sel=label==k
        axes[1].scatter(view[sel,0],view[sel,1],s=16,alpha=.72,label=name,c=c)
    axes[1].set(title="Final product activations",xlabel="Shared PCA component 1",ylabel="Shared PCA component 2")
    axes[1].legend(frameon=False,fontsize=7,title="Cache support")
    for mode in ("fixed","affine","product"):
        v=np.array([[q["rows"][mode][str(age)]["geometry"]["label_neighbor_agreement"]-
                     q["rows"][mode][str(age)]["geometry"]["within_document_sham"] for age in x] for q in reports])
        axes[2].plot(x,np.mean(v,axis=0),"-o",color=COLORS[mode],label=NAMES[mode],markersize=4)
        axes[2].fill_between(x,v.min(0),v.max(0),color=COLORS[mode],alpha=.13)
    axes[2].axhline(0,color="#61717e",lw=.8)
    axes[2].set_xscale("symlog",linthresh=32)
    axes[2].set_xticks(x,x)
    axes[2].set(title="Support structure in 64 dimensions",xlabel="Optimizer steps",ylabel="Neighbor agreement above sham")
    for ax in axes:
        clean(ax)
    fig.savefig(images/"native-learning-geometry.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("main",type=Path)
    p.add_argument("transfer",type=Path)
    p.add_argument("geometry",type=Path,nargs=3)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    read=lambda path:json.loads(path.read_text())
    main(read(a.main),read(a.transfer),a.output)
    geometry([read(p) for p in a.geometry],a.output)
