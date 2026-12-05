"""Validate and visualize how fixed-label shortcuts change under new data."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report import PANELS,SEEDS,load,paired

AGES=("0","16","64","256","1024","2048")
ARMS=("retain","reset_address","reset_reader","cold")
LABELS=dict(zip(ARMS,("Keep all weights","Reset address","Reset value reader","Reset whole model"),strict=True))
COLORS=dict(zip(ARMS,("#ad4e48","#567ead","#c4822d","#277954"),strict=True))


def summarize(root):
    main=[load(root,f"held-{s}.safe.json.gz") for s in SEEDS]
    fit=[load(root,f"recovery-fit-{s}.safe.json") for s in SEEDS]
    held=[load(root,f"recovery-held-{s}.safe.json") for s in SEEDS]
    for f,h,old in zip(fit,held,main,strict=True):
        assert f["audit"]["assignment_counts"]==[4096]*16
        assert f["targets"]==131072 and f["steps"]==2048
        assert h["panels"]==old["panels"]
        assert set(h["arms"])==set(ARMS)
        assert all(set(a)==set(AGES) for a in h["arms"].values())
        for p in PANELS:
            for key in ("address_top1","both_correct","nll","gold_mass"):
                lhs=h["arms"]["retain"]["0"]["eval"][p][key]
                rhs=old["regimes"]["historical"]["dot"]["4096"]["eval"][p][key]
                assert abs(lhs-rhs)<1e-6
    out={}
    for arm in ARMS:
        out[arm]={}
        for age in AGES:
            group=[h["arms"][arm][age] for h in held]
            out[arm][age]={"orientation":paired(a["orientation"] for a in group),
                           "bias":paired(a["bias"] for a in group),
                           "eval":{p:{key:paired(a["eval"][p][key] for a in group)
                                      for key in group[0]["eval"][p]} for p in PANELS}}
    delta={arm:{p:{metric:paired(h["arms"][arm]["2048"]["eval"][p][metric]-
                                  h["arms"]["cold"]["2048"]["eval"][p][metric] for h in held)
                    for metric in ("address_top1","both_correct","nll")} for p in PANELS}
             for arm in ARMS if arm!="cold"}
    return {"by_age":out,"delta_vs_cold":delta,"seed_order":SEEDS,"targets_per_fit":131072}


def draw(data,output):
    fig, axes=plt.subplots(2,2,figsize=(11.4,7.5),layout="constrained",facecolor="white")
    colors=COLORS
    addr, answer, read, split=axes.flat
    x=range(len(AGES))
    for arm in ARMS:
        trace=data["by_age"][arm]
        opts=dict(color=colors[arm],lw=1.8,marker="o",ms=3.5,label=LABELS[arm])
        addr.plot(x,[100*trace[a]["eval"]["checkerboard"]["address_top1"]["mean"] for a in AGES],**opts)
        answer.plot(x,[100*trace[a]["eval"]["unbalanced"]["both_correct"]["mean"] for a in AGES],**opts)
        for j,ls in enumerate(("-","--",":")):
            read.plot(x,[trace[a]["orientation"]["seeds"][j] for a in AGES],
                      color=colors[arm],ls=ls,lw=1.2,alpha=.85)
        result=trace["256"]["eval"]["checkerboard"]
        split.scatter([100*v for v in result["gold_mass"]["seeds"]],
                      [100*v for v in result["address_top1"]["seeds"]],s=44,color=colors[arm],
                      alpha=.75,label=LABELS[arm],edgecolor="white",linewidth=.4)
    for ax,title,label in ((addr,"Recovering the address","Held address top-1 (%)"),
                           (answer,"Following independent payloads","Both unbalanced answers correct (%)"),
                           (read,"Correcting the learned value direction","Forced value contrast (half logit gap)")):
        ax.set(title=title,xticks=range(len(AGES)),xticklabels=AGES,
               xlabel="Updates on independent labels",ylabel=label)
    split.set(title="Mass and address rank at 256 updates",xlabel="Mean mass on the target row (%)",
              ylabel="Held address top-1 (%)",xlim=(-3,103),ylim=(-3,103))
    addr.set_ylim(0,104)
    addr.legend(frameon=False,fontsize=8,loc="lower right")
    read.axhline(0,color="#aab6c3",ls=":",lw=1)
    read.plot([],[],color="#48566a",label="Seed 1")
    read.plot([],[],color="#48566a",label="Seed 2",ls="--")
    read.plot([],[],color="#48566a",label="Seed 3",ls=":")
    read.legend(frameon=False,fontsize=8,ncols=3,loc="upper left")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
        ax.title.set_weight("bold")
        ax.title.set_color("#182842")
    fig.suptitle("Can a shortcut-trained reader recover from better data?",fontsize=20,
                 color="#182842",fontweight="bold")
    fig.savefig(output,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    summary=summarize(a.receipts)
    draw(summary,a.figure)
    print(json.dumps(summary,sort_keys=True,allow_nan=False))
