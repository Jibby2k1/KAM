"""Validate paired receipts and plot learning, causal edits, and read geometry."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean,stdev
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS=("881431","881449","881461")
ARMS=("dot","kam","live_q","live_k","live_qk","bank_qk")
AGES=("0","64","256","1024","4096")
LABELS=dict(zip(ARMS,("Widened dot","Identity KAM","Context Q","Context K","Context Q+K","Bank Q+K"),strict=True))
COLORS=dict(zip(ARMS,("#536d8c","#9e671b","#429669","#4b72b6","#b93157","#765dac"),strict=True))
WIDTHS=("64","96")


def paired(values):
    assert len(values)==3 and all(math.isfinite(value) for value in values)
    avg=mean(values)
    radius=4.3026527299*stdev(values)/math.sqrt(3)
    return {"mean":avg,"seed_values":values,"t95":[avg-radius,avg+radius]}


def load(root):
    cats={kind:{seed:json.loads((root/f"{kind}-{seed}.safe.json").read_text()) for seed in SEEDS}
          for kind in ("fit","held")}
    fit,held=(cats[kind] for kind in ("fit","held"))
    assert len({r["train_sha256"] for r in fit.values()})==3
    assert len({r["dev_sha256"] for r in fit.values()})==1
    assert len({tuple(sorted(r["test_hashes"].items())) for r in held.values()})==1
    assert all(r["targets"]==262144 and r["steps"]==4096 for r in fit.values())
    assert all(set(r["arms"])==set(ARMS) for r in fit.values())
    counts={arm:fit[SEEDS[0]]["arms"][arm]["trainable"] for arm in ARMS}
    assert len(set(counts[a] for a in ARMS if a!="dot"))==1
    assert abs(counts["dot"]/counts["kam"]-1)<.01
    for r in held.values():
        assert set(r["cells"])==set(ARMS)
        assert all(set(row)==set(AGES) for row in r["cells"].values())
        for arm,ages in r["cells"].items():
            for age,widths in ages.items():
                assert set(widths)==set(WIDTHS)
                for row in widths.values():
                    assert 0<=row["both"]<=row["accuracy"]<=1
                    assert row["both"]>=2*row["accuracy"]-1-1e-10
                    assert len(row["target_attention_mass"])==2
                    assert all(len(h)==4 and all(0<=a<=1 for a in h)
                               for h in row["target_attention_mass"])
                    assert ("bank_off_both" in row)==(arm!="dot" and age=="4096")
                    assert abs(row["necessity"]-row["sufficiency"])<1e-6
    return fit,held,counts


def summarize(root):
    fit,held,counts=load(root)
    trajectory={}
    contrasts={}
    for width in WIDTHS:
        trajectory[width]={}
        for arm in ARMS:
            trajectory[width][arm]={}
            for age in AGES:
                rows=[held[s]["cells"][arm][age][width] for s in SEEDS]
                scalars={key:paired([r[key] for r in rows]) for key in rows[0]
                         if key not in ("target_attention_mass","target_attention_top1")}
                wrong=[1-2*r["accuracy"]+r["both"] for r in rows]
                scalars["both_wrong"]=paired(wrong)
                scalars["prediction_flip"]=paired([r["both"]+w for r,w in zip(rows,wrong,strict=True)])
                geometry={key:np.mean([r[key] for r in rows],axis=0).tolist()
                          for key in ("target_attention_mass","target_attention_top1")}
                trajectory[width][arm][age]={**scalars,**geometry}
        contrasts[width]={arm:{age:paired([
            held[s]["cells"][arm][age][width]["both"]-held[s]["cells"]["kam"][age][width]["both"]
            for s in SEEDS]) for age in AGES} for arm in ARMS if arm!="kam"}
    return {"trajectory":trajectory,"both_vs_identity_kam":contrasts,"trainable":counts,
            "optimizer_seconds":{a:[fit[s]["arms"][a]["optimizer_seconds"] for s in SEEDS] for a in ARMS},
            "seeds":SEEDS,"targets_per_fit":fit[SEEDS[0]]["targets"],
            "held_hashes":held[SEEDS[0]]["test_hashes"]}


def draw(data,out):
    fig, axes=plt.subplots(2,2,figsize=(11.8,8.1),layout="constrained",facecolor="white")
    for ax,width,title in zip(axes[0],WIDTHS,("Same length, unseen field pairs","Longer inputs, unseen field pairs"),strict=True):
        for arm in ARMS:
            by_age=data["trajectory"][width][arm]
            y=[100*by_age[a]["both"]["mean"] for a in AGES]
            reverse=[100*by_age[a]["both_wrong"]["mean"] for a in AGES]
            ax.plot(range(len(AGES)),y,label=LABELS[arm],color=COLORS[arm],marker="o",ms=3,lw=1.8)
            ax.plot(range(len(AGES)),reverse,color=COLORS[arm],ls="--",lw=1.3,alpha=.75)
        ax.set(title=title,xticks=range(len(AGES)),xticklabels=AGES,
               xlabel="Training updates",ylabel="Both correct / both wrong (%)")
        ax.set_ylim(bottom=0)
    axes[0,0].legend(ncols=2,fontsize=8,frameon=False)
    axes[0,1].plot([],[],color="#505b6b",label="Both correct")
    axes[0,1].plot([],[],ls="--",color="#505b6b",label="Both wrong")
    axes[0,1].legend(fontsize=8,frameon=False)
    cause=axes[1,0]
    for arm in ARMS:
        by_age=data["trajectory"]["96"][arm]
        need=[by_age[a]["necessity"]["mean"] for a in AGES]
        cause.plot(range(len(AGES)),need,color=COLORS[arm],lw=1.7)
    cause.axhline(0,lw=.8,color="#8b99aa")
    cause.set(title="Does the chosen cell control the answer?",xticks=range(len(AGES)),xticklabels=AGES,
              xlabel="Training updates",ylabel="Margin lost to target edit vs. sham")
    heat=axes[1,1]
    values=np.array([data["trajectory"]["96"][arm]["4096"]["target_attention_mass"]
                     for arm in ARMS]).reshape(len(ARMS),8)
    im=heat.imshow(values,vmin=0,vmax=max(.02,float(values.max())),aspect="auto",cmap="cividis")
    heat.set(title="Attention to the answer's value position",yticks=range(len(ARMS)),
             yticklabels=[LABELS[a] for a in ARMS],xticks=range(8),
             xticklabels=[f"{i}.{j}" for i in (1,2) for j in (1,2,3,4)],xlabel="Layer and head")
    fig.colorbar(im,ax=heat,label="Mean attention mass",shrink=.8)
    for ax in (axes[0,0],axes[0,1],cause):
        ax.grid(axis="y",alpha=.17)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    for ax in axes.flat:
        ax.title.set_color("#182842")
        ax.title.set_weight("bold")
    fig.suptitle("How the models learn a distant table lookup",fontsize=21,fontweight="bold",color="#182842")
    fig.savefig(out,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    data=summarize(a.receipts)
    draw(data,a.figure)
    print(json.dumps(data,sort_keys=True,allow_nan=False))
