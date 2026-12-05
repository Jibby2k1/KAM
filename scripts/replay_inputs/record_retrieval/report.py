"""Validate receipts and plot the learned symbol geometry and binding behavior."""
from argparse import ArgumentParser
import gzip
import json
import math
from pathlib import Path
from statistics import mean,stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS=("881431","881449","881461")
KINDS=("dot","silu","product")
ARMS=tuple(f"{kind}_{target}" for kind in KINDS for target in ("answer","aux"))
AGES=("0","16","64","256","1024","4096")
WIDTHS=("64","96","9x128")
MODELS={"dot":"Additive dot","silu":"SiLU","product":"Product score"}
COLORS={"dot":"#34587d","silu":"#b43859","product":"#217856"}
ARCHIVED_DEV = "f708e336653040915a0b10418eb60023886394919979af3f9d2c787655d37f49"
ARCHIVED_TRAIN = (
    "e67c967422369846dc115af7bb773fd785ed788ee4042d2d79162ecfb394e712",
    "b1ff3c0595d366be049f9ba278c51097a946ccfcd06faba49be49bc224ea45b9",
    "d50aa0d62ff8280acc7622ea38c700a659a066e89dbef8edcdb7dd2df4584285",
)


def read(root,name):
    path=root/name
    return json.loads(path.read_bytes() if path.suffix!=".gz" else gzip.decompress(path.read_bytes()))


def paired(v):
    v=list(v)
    assert len(v)==len(SEEDS) and all(math.isfinite(x) for x in v)
    avg=mean(v)
    delta=4.3026527299*stdev(v)/math.sqrt(len(SEEDS))
    return {"mean":avg,"seeds":v,"t95":[avg-delta,avg+delta]}


def collect(root):
    fits={s:read(root,f"fit-{s}.safe.json") for s in SEEDS}
    held={s:read(root,f"held-{s}.safe.json.gz") for s in SEEDS}
    readout={s:read(root,f"decompose-{s}.safe.json") for s in SEEDS}
    assert len({tuple(sorted(h["panels"].items())) for h in held.values()})==1
    assert held[SEEDS[0]]["panels"]["64"]=="fdaea9f198d8c7068c5ee1ffab2c1500c4501640bbb6fd49c6484227f10f262e"
    assert held[SEEDS[0]]["panels"]["96"]=="b3e09b743dd1a5057a707e1307387c240dcf86ad97de4f91c5c8e573c7dd4778"
    assert held[SEEDS[0]]["panels"]["9x128"]=="4ef7c85cda76aca03ad1ae9b4c1f4c066988a67aaf87213602d85bf7de4d395c"
    assert len({len(set(f["init_sha256"].values())) for f in fits.values()})==1
    for seed, sha in zip(SEEDS,ARCHIVED_TRAIN,strict=True):
        f,h,d=fits[seed],held[seed],readout[seed]
        assert f["seals"]=={"dev":ARCHIVED_DEV,"train":sha}
        assert f["steps"]==4096 and f["targets"]==262144
        assert len(set(f["init_sha256"].values()))==1
        assert set(h["arms"])==set(d["arms"])==set(f["arms"])==set(ARMS)
        assert h["panels"]==d["panels"] and h["pairs"]=={"64":2048,"96":2048,"9x128":4608}
        for arm in ARMS:
            assert set(h["arms"][arm])==set(d["arms"][arm])==set(AGES)
            for age in AGES:
                for w in WIDTHS:
                    stats=h["arms"][arm][age]["eval"][w]
                    dd=d["arms"][arm][age][w]
                    assert 0<=stats["both_correct"]<=stats["answer_accuracy"]<=1
                    assert h["symbolic"][w]["both_correct"]==1
                    if w!="9x128":
                        assert stats["only_left_accuracy"]==stats["only_right_accuracy"]==.5
                    assert dd["max_abs_reconstruction_error"]<2e-5
                    if dd["pairs_with_a_logit_near_cutoff"]==0:
                        assert abs(dd["strict_both"]-stats["both_correct"])<1e-12
    trajectory={}
    for arm in ARMS:
        trajectory[arm]={}
        for age in AGES:
            entries=[held[s]["arms"][arm][age] for s in SEEDS]
            metrics={w:{key:paired(e["eval"][w][key] for e in entries)
                        for key in entries[0]["eval"][w]} for w in WIDTHS}
            g={key:[paired(e["geometry"][key][i] for e in entries) for i in (0,1)]
               for key in ("diagonal_gap","symbol_top1")}
            rr={w:{key:paired(readout[s]["arms"][arm][age][w][key] for s in SEEDS)
                    for key in ("value_direction","center","mean_correct_label_mass",
                                "bias_limited_despite_signed_signal","address_correct_but_not_strict")}
                for w in WIDTHS}
            trajectory[arm][age]={"score":metrics,"geometry":g,"readout":rr}
    comparisons={}
    for left,right in (("dot_aux","dot_answer"),("silu_aux","silu_answer"),
                       ("product_aux","product_answer"),("silu_aux","dot_aux"),
                       ("product_aux","dot_aux"),("silu_answer","dot_answer"),
                       ("product_answer","dot_answer")):
        comparisons[f"{left}_minus_{right}"]={
            age:{w:{m:paired(h["arms"][left][age]["eval"][w][m]-
                              h["arms"][right][age]["eval"][w][m] for h in held.values())
                     for m in ("address_top1","both_correct","gold_mass","nll")}
                 for w in WIDTHS} for age in AGES}
    figure_mats={kind:held[SEEDS[1]]["arms"][kind]["64"]["geometry"]["affinities"]
                 for kind in ("dot_answer","dot_aux")}
    return {"trajectory":trajectory,"contrasts":comparisons,"figure_affinity":figure_mats,
            "targets_per_fit":262144,"panels":held[SEEDS[0]]["panels"],
            "parameters":{arm:fits[SEEDS[0]]["arms"][arm]["parameters"] for arm in ARMS},
            "train_times":{arm:[fits[s]["arms"][arm]["optimizer_seconds"] for s in SEEDS] for arm in ARMS}}


def figure(summary,dest):
    fig=plt.figure(figsize=(11.8,7.3),layout="constrained")
    grid=fig.add_gridspec(2,4,height_ratios=(1.06,1))
    address=fig.add_subplot(grid[0,:2])
    retrieval=fig.add_subplot(grid[0,2:])
    for arm in ARMS:
        kind, target=arm.split("_")
        opts=dict(color=COLORS[kind],marker="o",ms=3,lw=1.7,
                  ls="-" if target=="aux" else "--")
        for ax,w,metric in ((address,"64","address_top1"),(retrieval,"9x128","both_correct")):
            series=[100*summary["trajectory"][arm][age]["score"][w][metric]["mean"] for age in AGES]
            objective="address loss" if target=="aux" else "answer only"
            ax.plot(range(len(AGES)),series,label=f"{MODELS[kind]} · {objective}",**opts)
    for ax,title,label in ((address,"Finding the right row","Address top-1 (%)"),
                           (retrieval,"Reading both answers with nine records","Both worlds correct (%)")):
        ax.set(title=title,xticks=range(len(AGES)),xticklabels=AGES,
               xlabel="Training updates",ylabel=label,ylim=(-3,104))
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.title.set_weight("bold")
    address.legend(frameon=False,fontsize=8,ncols=2,loc="lower right")
    im=None
    map_axes=[]
    for pos,(arm,j,title) in enumerate((("dot_answer",0,"Answer only · field 1"),
                                       ("dot_answer",1,"Answer only · field 2"),
                                       ("dot_aux",0,"Address loss · field 1"),
                                       ("dot_aux",1,"Address loss · field 2"))):
        ax=fig.add_subplot(grid[1,pos])
        map_axes.append(ax)
        vals=summary["figure_affinity"][arm][j]
        im=ax.imshow(vals,vmin=-1,vmax=1,cmap="coolwarm",origin="lower",aspect="equal")
        ax.set(title=title,xlabel="Record symbol",xticks=(0,7,15,23),yticks=(0,7,15,23))
        if pos==0:
            ax.set_ylabel("Query symbol")
        ax.title.set_weight("bold")
    fig.colorbar(im,ax=map_axes,shrink=.76,label="Cosine affinity at step 64")
    fig.suptitle("What changes when the model learns a record address?",fontsize=21,
                 fontweight="bold",color="#182842")
    fig.savefig(dest,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    result=collect(a.receipts)
    figure(result,a.figure)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
