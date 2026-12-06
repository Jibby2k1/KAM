"""Audit the selected archived calibrators and visualize their probability behavior."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from fit_address import SEEDS, read, sha, write
from fit_receiver_factors import load, prepare

BINS = np.linspace(0,1,11)
MODES = ("global","calibrated")


def grouped_bins(group_id, probability, event):
    n=int(group_id.max())+1
    j=np.searchsorted(BINS[1:-1],probability,side="right")
    address=10*group_id+j
    components=(np.ones(len(event)),probability,event,(event-probability)**2)
    return np.stack([np.bincount(address,weights=w,minlength=10*n).reshape(n,10)
                     for w in components],-1)


def reliability(panels):
    def divide(x,y):
        return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
    def encode(a):
        return [float(x) if np.isfinite(x) else None for x in a]
    counts,prob,events,sq = panels.sum((0,1)).T
    error=abs(events-prob).sum()/counts.sum()
    return dict(counts=counts.astype(int).tolist(),probability=encode(divide(prob,counts)),
                observed=encode(divide(events,counts)),ece=float(error),brier=float(sq.sum()/counts.sum()))


@torch.inference_mode()
def run(root, out):
    folder=root/"receiver_factors"
    with np.load(folder/"validation.npz",allow_pickle=False) as data:
        labels=data["groups"]
        n_windows=len(labels)
        width=data[f"{SEEDS[0]}_member"].shape[1]
        groups=np.repeat(np.unique(labels,return_inverse=True)[1],width)
    observations={k:{m:[] for m in MODES} for k in ("membership","top_token_on_hits")}
    fits={}
    for seed in SEEDS:
        raw,host,stamp=load(folder,"validation",seed)
        receipt=root/"receiver_calibration"/f"{seed}.json"
        obj=read(receipt)
        assert obj["validation"]==sha(folder/"validation.json") and obj["seal"]==sha(root/"FIT_SEAL.json")
        assert obj["rates"]==sha(root/"SUPPORT_RATES.json") and obj["seed"]==seed
        assert stamp["groups"]==len(host)
        scales=tuple(torch.tensor(x,dtype=torch.float64) for x in obj["scales"])
        d=prepare(raw,scales)
        x,base,hit=d["mass"]
        y,old,winner=d["cond"]
        mask=hit.bool().numpy()
        evidence={}
        parameters={key:torch.tensor(obj[key]["chosen"]["weight"],dtype=torch.float64)
                    for key in ("membership","conditional")}
        for mode in MODES:
            m0 = base if mode=="global" else base+x@parameters["membership"]
            token = old if mode=="global" else old+y@parameters["conditional"]
            mass=float(F.binary_cross_entropy_with_logits(m0,hit))
            nll=float(F.cross_entropy(token,winner))
            key="initial" if mode=="global" else "chosen"
            expected=lambda name:obj[name][key] if mode=="global" else obj[name][key]["dev"]
            assert abs(mass-expected("membership"))<1e-9 and abs(nll-expected("conditional"))<1e-9
            pred,top=token.softmax(-1).max(-1)
            observations["membership"][mode].append(grouped_bins(groups,m0.sigmoid().numpy(),hit.numpy()))
            # Fixed-length group axis is needed even if one host has no eligible hits.
            actual=(top==winner).numpy().astype(float)
            g=groups[mask]
            grouped=grouped_bins(g,pred.numpy(),actual)
            count=len(host)-len(grouped)
            if count>0:
                grouped=np.pad(grouped,((0,count),(0,0),(0,0)))
            observations["top_token_on_hits"][mode].append(grouped)
            evidence[mode]=dict(membership_loss=mass,inside_token_loss=nll,
                                top_token_accuracy=float(actual.mean()))
        actual_gain=evidence["global"]["membership_loss"]-evidence["calibrated"]["membership_loss"]
        actual_gain+=float(hit.mean())*(evidence["global"]["inside_token_loss"]-evidence["calibrated"]["inside_token_loss"])
        assert abs(actual_gain-obj["validation_ordinary_gain"]["combined"])<1e-9
        fits[str(seed)]=dict(**evidence,receipt=sha(receipt),hits=int(hit.sum()),targets=len(hit))
    stats={section:{mode:reliability(np.stack(bins)) for mode,bins in states.items()}
           for section,states in observations.items()}
    result=dict(validation=sha(folder/"validation.json"),groups=len(host),windows=n_windows,stats=stats,fits=fits)
    write(out/"archival-calibration-check.json",result)
    plot(stats,out/"archival-calibration-reliability.png")


def plot(stats,output):
    fig,axes=plt.subplots(1,2,figsize=(10.6,5.1),sharex=True,sharey=True,facecolor="#f7f8f4")
    fig.subplots_adjust(left=.11,right=.96,top=.72,bottom=.19,wspace=.22)
    fig.text(.07,.92,"Are the two probability predictions calibrated?",fontsize=19,color="#25394b",weight="bold")
    fig.text(.07,.85,"Archived validation · original versus fitted receiver · three paired seeds pooled",
             fontsize=11,color="#4e6172")
    for ax,(title,data) in zip(axes,(("Target belongs to shortlist",stats["membership"]),
                                  ("Top token is right, given a hit",stats["top_token_on_hits"])),strict=True):
        for m,color,name in (("global","#526d88","Frozen global"),("calibrated","#168176","Calibrated")):
            d=data[m]
            pts=[(x,y,n) for x,y,n in zip(d["probability"],d["observed"],d["counts"],strict=True) if x is not None]
            x,y,n=np.asarray(pts).T
            ax.plot(x,y,color=color,label=name)
            ax.scatter(x,y,s=20+55*n/n.max(),color=color)
        ax.plot([0,1],[0,1],color="#9ca9a6",ls="--",lw=1)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",aspect="equal")
        ax.set_title(title,loc="left",color="#25394b",weight="bold")
        ax.set_facecolor("#f7f8f4")
        ax.grid(color="#dce8e3",linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Observed frequency")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.035),ncols=2,frameon=False)
    fig.savefig(output,dpi=163)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    run(a.root,a.output)
