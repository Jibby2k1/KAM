"""Compare learned final-state adapter output spans without choosing a projection."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SEEDS=(220517,220531,220549)
ARMS=("factorized","mixture","adapter_only")
LABELS={"factorized":"Factorized","mixture":"Mixture","adapter_only":"Adapter only"}
BG="#f7f8f4"
INK="#243a4b"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source(root):
    fits={}
    basis={}
    metrics={}
    width=rank=None
    for seed in SEEDS:
        d=root/"joint"/str(seed)
        receipt=d/"receipt.json"
        fit=json.loads(receipt.read_text())
        assert fit["seed"]==seed and fit["history"][-1]["targets"]==262144
        fits[str(seed)]=digest(receipt)
        for arm,step in itertools.product(ARMS,(1,2)):
            p=d/f"{arm}-{step}.pt"
            assert fit["history"][step]["weights"][arm]==digest(p)
            weights=torch.load(p,map_location="cpu",weights_only=True)
            up=weights["up.weight"].double().numpy()
            down=weights["down.weight"].double().numpy()
            assert up.shape==(down.shape[1],down.shape[0])
            width,rank=up.shape
            u,s,_=np.linalg.svd(up,full_matrices=False)
            assert (s>1e-12).all()
            k=(seed,arm,step)
            basis[k]=u
            # The singular values of the Jacobian at zero come from a small core.
            _,r=np.linalg.qr(down.T,mode="reduced")
            _,c=np.linalg.qr(up,mode="reduced")
            j=np.linalg.svd(.5*c@r.T,compute_uv=False)
            fractions=j**2/np.sum(j**2)
            metrics[k]=dict(rank=rank,jacobian_zero_singular=j.tolist(),
                            jacobian_zero_effective_rank=float(np.exp(-(fractions*np.log(fractions)).sum())))
    return fits,basis,metrics,width,rank


def overlap(a,b):
    return float(np.linalg.norm(a.T@b,ord="fro")**2/a.shape[1])


def analyze(root):
    fits,bases,metrics,width,rank=source(root)
    assert width==2048 and rank==32
    index=list(itertools.product(SEEDS,ARMS))
    paired=np.array([[overlap(bases[*a,2],bases[*b,2]) for b in index] for a in index])
    rng=np.random.default_rng(518193)
    reference=bases[SEEDS[0],ARMS[0],2]
    random=[overlap(reference,np.linalg.qr(rng.standard_normal((width,rank)),mode="reduced")[0])
            for _ in range(64)]
    def lines(x):
        return dict(mean=float(np.mean(x)),min=float(np.min(x)),max=float(np.max(x)))
    within=[paired[i,j] for i,a in enumerate(index) for j,b in enumerate(index)
            if i<j and a[0]==b[0]]
    between=[paired[i,j] for i,a in enumerate(index) for j,b in enumerate(index)
             if i<j and a[0]!=b[0] and a[1]==b[1]]
    revisited={a:[overlap(bases[s,a,1],bases[s,a,2]) for s in SEEDS] for a in ARMS}
    return dict(size=[width,rank],fit_receipts=fits,labels=[dict(seed=s,arm=a) for s,a in index],
                same_seed_different_arm=lines(within),different_seed_same_arm=lines(between),
                isotropic_reference=dict(expected=rank/width,finite_null=lines(random)),
                training_span_overlap={k:lines(v) for k,v in revisited.items()},
                final_matrix=paired.tolist(),
                zero_jacobian={f"{s}-{a}-{t}":v for (s,a,t),v in metrics.items()})


def plot(d,out):
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,5.4),facecolor=BG,
                           gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.11,right=.965,top=.70,bottom=.24,wspace=.42)
    fig.text(.064,.925,"How closely do the learned adapter directions align?",
             fontsize=18,weight="bold",color=INK)
    fig.text(.064,.848,"Principal-angle comparison of the final 32-dimensional output spans",
             fontsize=10,color=INK)
    img=a.imshow(np.array(d["final_matrix"])*100,cmap="YlGnBu",vmin=0,vmax=100)
    a.set_title("Final subspace overlap (%)",loc="left",weight="bold",fontsize=11,color=INK)
    labels=[LABELS[x["arm"]] for x in d["labels"]]
    a.set_xticks(range(len(labels)),labels=labels,rotation=55,ha="right",fontsize=7)
    a.set_yticks(range(len(labels)),labels=labels,fontsize=7)
    for k in (2.5,5.5):
        a.axhline(k,color="white",lw=1.2)
        a.axvline(k,color="white",lw=1.2)
    cb=fig.colorbar(img,ax=a,shrink=.82,pad=.06)
    cb.ax.tick_params(labelsize=8)
    means=[d["isotropic_reference"]["finite_null"],d["different_seed_same_arm"],
           d["same_seed_different_arm"]]
    x=np.arange(len(means))
    val=np.array([m["mean"]*100 for m in means])
    b.set_facecolor(BG)
    b.spines[["top","right"]].set_visible(False)
    b.grid(axis="y",color="#dce8e3",linewidth=.7)
    b.set_axisbelow(True)
    b.bar(x,val,color=["#8da0a0","#417594","#177c70"],width=.60,alpha=.8)
    b.vlines(x,[m["min"]*100 for m in means],[m["max"]*100 for m in means],color=INK,lw=1.1)
    b.set_xticks(x,labels=("Random\nsubspaces","Same arm\nacross seeds","Same seed\nacross arms"),fontsize=9)
    b.set_title("Matched and null comparisons",loc="left",weight="bold",fontsize=11,color=INK)
    b.set_ylabel("Mean squared principal cosine (%)",fontsize=9)
    b.set_ylim(0,105)
    fig.savefig(out,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    result=analyze(a.root)
    a.summary.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    plot(result,a.figure)
