"""Check the matched label distributions and visualize the causal learning contrast."""
from argparse import ArgumentParser
import gzip
import json
import math
from pathlib import Path
from statistics import mean,stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS=("881431","881449","881461")
REGIMES=("historical","balanced","anchor","iid_dose","iid_full")
KINDS=("dot","silu","product")
AGES=("0","16","64","256","1024","4096")
PANELS=("checkerboard","balanced","unbalanced","uniform","nine_records")
COLORS=dict(zip(REGIMES,("#aa4a43","#8b5faa","#cc821d","#527aac","#218375"),strict=True))
NAMES=dict(zip(REGIMES,("Historical","Uniform balanced","12.5% uniform labels","12.5% IID labels","100% IID labels"),strict=True))
MARKER={"dot":"o","silu":"s","product":"^"}
SEED_MD=(0,1,2)


def load(root,name):
    f=root/name
    return json.loads(gzip.decompress(f.read_bytes()) if f.suffix==".gz" else f.read_bytes())


def paired(v):
    v=list(v)
    assert len(v)==3 and all(math.isfinite(x) for x in v)
    avg=mean(v)
    delta=4.3026527299*stdev(v)/math.sqrt(3)
    return {"mean":avg,"seeds":v,"t95":[avg-delta,avg+delta]}


def summarize(root,previous):
    fit={s:load(root,f"fit-{s}.safe.json") for s in SEEDS}
    held={s:load(root,f"held-{s}.safe.json.gz") for s in SEEDS}
    orig=load(previous,"summary.safe.json")
    assert all(v["targets"]==262144 and v["steps"]==4096 for v in fit.values())
    assert len({x["layout_sha256"] for x in fit.values()})==3
    first=held[SEEDS[0]]
    assert set(first["panels"])==set(PANELS)
    expect={"checkerboard":"64","nine_records":"9x128"}
    assert {p:first["panels"][p] for p in expect}=={p:orig["panels"][w] for p,w in expect.items()}
    by_age={}
    eligible={}
    historical_replay={}
    for seed,frame in fit.items():
        assert len(set(frame["initial"].values()))==1
        assert set(frame["regimes"])==set(REGIMES)
        assert all(len(f["audit"]["assignment_counts"])==16 for f in frame["regimes"].values())
        assert frame["regimes"]["historical"]["train_sha256"]==frame["archived_train_sha256"]
        assert held[seed]["panels"]==first["panels"]
        assert held[seed]["pairs"]=={"checkerboard":2048,"balanced":1536,"unbalanced":2560,
                                      "uniform":512,"nine_records":4608}
        for r in REGIMES:
            item=frame["regimes"][r]
            assert item["audit"]["payload_label_totals"]==[131072,131072]
            expected={"historical":0,"balanced":131072,"anchor":16384,"iid_dose":16384,"iid_full":131072}[r]
            assert item["audit"]["scheduled_layouts"]==expected
            if r=="iid_full":
                assert item["audit"]["assignment_counts"]==[8192]*16
            if r=="historical":
                assert item["audit"]["changed_layouts"]==0
            assert all(next(iter(d["dev"])) in AGES and d["parameters"]==1602
                       for d in item["scores"].values())
        for r in REGIMES:
            assert set(held[seed]["regimes"][r])==set(KINDS)
            for kind in KINDS:
                assert set(held[seed]["regimes"][r][kind])==set(AGES)
                for case in held[seed]["regimes"][r][kind].values():
                    assert set(case["eval"])==set(PANELS)
                    assert len(case["diagonal_gap"])==2 and all(-2<=v<=2 for v in case["diagonal_gap"])
                    assert all(0<=e["both_correct"]<=e["answer_accuracy"]<=1 for e in case["eval"].values())
                    assert case["eval"]["checkerboard"]["only_left_accuracy"]==.5
                    assert case["eval"]["checkerboard"]["only_right_accuracy"]==.5
        old=load(previous,f"held-{seed}.safe.json.gz")
        replay={}
        for kind in KINDS:
            before=old["arms"][kind+"_answer"]
            here=held[seed]["regimes"]["historical"][kind]
            replay[kind]={metric:max(abs(here[age]["eval"][p][metric]-before[age]["eval"][w][metric])
                                     for age in AGES for p,w in expect.items())
                          for metric in ("address_top1","both_correct","nll")}
        historical_replay[seed]=replay
    for r in REGIMES:
        by_age[r]={}
        eligible[r]={}
        for kind in KINDS:
            by_age[r][kind]={}
            for t in AGES:
                v=[h["regimes"][r][kind][t] for h in held.values()]
                by_age[r][kind][t]={"value_direction":paired(x["value_direction"] for x in v),
                                    "value_center":paired(x["value_center"] for x in v),
                                    "diagonal_gap":[paired(x["diagonal_gap"][f] for x in v) for f in (0,1)],
                                    "eval":{p:{key:paired(x["eval"][p][key] for x in v)
                                               for key in v[0]["eval"][p]} for p in PANELS}}
            end=[x["regimes"][r][kind]["4096"] for x in held.values()]
            eligible[r][kind]=[{"positive_readout":x["value_direction"]>0,
                                  "perfect_address":x["eval"]["checkerboard"]["address_top1"]==1.,
                                  "perfect_unbalanced":x["eval"]["unbalanced"]["both_correct"]==1.}
                                 for x in end]
    contrast={r:{kind:{p:{m:paired(h["regimes"][r][kind]["4096"]["eval"][p][m]-
                                   h["regimes"]["historical"][kind]["4096"]["eval"][p][m] for h in held.values())
                         for m in ("address_top1","both_correct","nll")} for p in PANELS}
                 for kind in KINDS} for r in REGIMES if r!="historical"}
    return {"by_age":by_age,"contrast_vs_historical":contrast,"replay_delta":historical_replay,
            "eligible":eligible,"seeds":SEEDS,"panels":first["panels"],"targets_per_fit":262144,
            "symbolic":first["symbolic"]}


def draw(data,out):
    fig, axes=plt.subplots(2,2,figsize=(11.7,7.9),layout="constrained",facecolor="white")
    address, unbalanced, direction, endpoint=axes.flat
    for r in REGIMES:
        dot=data["by_age"][r]["dot"]
        x=range(len(AGES))
        opts=dict(color=COLORS[r],marker="o",ms=3,lw=1.75,label=NAMES[r])
        address.plot(x,[100*dot[a]["eval"]["checkerboard"]["address_top1"]["mean"] for a in AGES],**opts)
        unbalanced.plot(x,[100*dot[a]["eval"]["unbalanced"]["both_correct"]["mean"] for a in AGES],**opts)
        for i in SEED_MD:
            direction.plot(x,[dot[a]["value_direction"]["seeds"][i] for a in AGES],
                           color=COLORS[r],lw=1.2,alpha=.8,ls=("-","--",":")[i])
        for kind in KINDS:
            v=data["by_age"][r][kind]["4096"]
            for i in SEED_MD:
                p=v["eval"]["checkerboard"]["gold_mass"]["seeds"][i]
                value=v["value_direction"]["seeds"][i]
                endpoint.scatter(100*p,value,marker=MARKER[kind],color=COLORS[r],
                                 alpha=.72,s=26,edgecolor="white",linewidth=.35)
    for ax,title,lab in ((address,"Learning the correct address","Held address top-1 (%)"),
                         (unbalanced,"Changing only the held payloads","Both answers correct (%)"),
                         (direction,"Which way the value reader points","Forced value contrast (half logit gap)")):
        ax.set(title=title,xticks=range(len(AGES)),xticklabels=AGES,
               xlabel="Training updates",ylabel=lab)
    address.set(ylim=(0,104))
    unbalanced.set(ylim=(0,104))
    address.legend(frameon=False,fontsize=8,ncols=2,loc="lower right")
    direction.axhline(0,color="#aab6c3",ls=":",lw=1)
    direction.plot([],[],color="#505b6b",label="Seed 1")
    direction.plot([],[],color="#505b6b",ls="--",label="Seed 2")
    direction.plot([],[],color="#505b6b",ls=":",label="Seed 3")
    direction.legend(frameon=False,fontsize=8,ncols=3,loc="upper left")
    endpoint.axhline(0,color="#aab6c3",ls=":",lw=1)
    endpoint.set(title="Separating routing from value orientation",xlabel="Probability on the correct row (%)",
                 ylabel="Final forced value contrast",xlim=(-3,103))
    for kind in KINDS:
        endpoint.scatter([],[],marker=MARKER[kind],color="#505b6b",label={"dot":"Dot","silu":"SiLU","product":"Product"}[kind])
    endpoint.legend(frameon=False,fontsize=8,loc="center")
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.title.set_weight("bold")
        ax.title.set_color("#182842")
    fig.suptitle("Can better training labels replace address supervision?",fontsize=20,fontweight="bold",color="#182842")
    fig.savefig(out,dpi=170,facecolor="white")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    result=summarize(a.receipts,a.previous)
    draw(result,a.figure)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
