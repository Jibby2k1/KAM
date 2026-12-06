"""Show how supervision moves actual hard retrieval across checkpoints."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARMS=("dot","positive","sham")
SEEDS=(220517,220531,220549)
AGES=(0,64,256,512,1024)
BANDS=("near","far")
STYLE=dict(dot=("NLL-only dot","#61748a"),positive=("Correct address labels","#177b73"),sham=("Shifted labels","#a65c40"))


def aggregate(folder):
    rows={arm:[json.loads((folder/f"{s}-{arm}.json").read_text()) for s in SEEDS] for arm in ARMS}
    all_runs=[x for block in rows.values() for x in block]
    assert len({x["seal"] for x in all_runs})==len({x["protocol"] for x in all_runs})==1
    groups=sorted(rows["dot"][0]["ages"]["0"]["boundary"]["near"])
    assert len(groups)==32
    tab={}
    raw={}
    for arm,traces in rows.items():
        assert [(r["arm"],r["seed"]) for r in traces]==[(arm,s) for s in SEEDS]
        tab[arm]={}
        raw[arm]={}
        for age in AGES:
            entry=[r["ages"][str(age)] for r in traces]
            tab[arm][age]=dict(boundary={},geometry={})
            raw[arm][age]={}
            for band in BANDS:
                assert all(set(r["boundary"][band])==set(groups) for r in entry)
                data=np.array([[r["boundary"][band][h] for h in groups] for r in entry])
                n,hit,finite,actual,ties,guaranteed,gap=data.sum((0,1))
                assert all(data.shape[k]==n for k,n in enumerate((3,32,7)))
                assert n==finite+guaranteed and 0<=actual+guaranteed<=hit<=actual+guaranteed+ties
                tab[arm][age]["boundary"][band]=dict(opportunity=int(n/len(SEEDS)),support=hit/n,
                    margin=gap/finite,tie_rate=ties/n,strict_rate=actual/n,guaranteed_rate=guaranteed/n)
                raw[arm][age][band]=data
            for kind in ("key","query"):
                tab[arm][age]["geometry"][kind]={k:float(np.mean([r["geometry"][kind][k] for r in entry]))
                      for k in ("dimension","mean_length","alignment")}
    stats={}
    rng=np.random.default_rng(115989)
    host=rng.multinomial(32,np.full(32,1/32),size=16000)
    seed=rng.multinomial(3,np.full(3,1/3),size=len(host))
    for band in BANDS:
        stats[band]={}
        pos=raw["positive"][1024][band]
        n=pos[...,0]
        assert all(np.array_equal(n,raw[a][t][band][...,0]) for a in ARMS for t in AGES)
        for arm in ("dot","sham"):
            delta=pos[...,1]-raw[arm][1024][band][...,1]
            den=host@n.T
            num=host@delta.T
            stats[band][arm]=dict(mean=float(delta.sum()/n.sum()),
                seed_effects=(delta.sum(1)/n.sum(1)).tolist(),
                source_seed_ci=np.quantile((num*seed).sum(1)/(den*seed).sum(1),[.025,.975]).tolist())
    return tab,stats


def draw(tab,out):
    fig,axes=plt.subplots(2,2,figsize=(11.8,7),layout="constrained")
    for i,band in enumerate(BANDS):
        for j,(name,label,title) in enumerate((
             ("support","Recoveries (%)","Recovery when the correct token is eligible"),
             ("margin","Mean finite score gap","Correct score minus slot threshold"),
        )):
            ax=axes[i,j]
            for arm in ARMS:
                text,c=STYLE[arm]
                v=[tab[arm][a]["boundary"][band][name]*(100 if name=="support" else 1) for a in AGES]
                ax.plot(AGES,v,color=c,label=text,linewidth=2,marker="o",markersize=4)
            ax.set(title=f"{band.title()} · {title}",xlabel="Optimizer step",ylabel=label)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.16)
            ax.set_axisbelow(True)
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.suptitle("The hard retrieval boundary as address supervision learns",fontsize=18,fontweight="bold")
    fig.savefig(out,dpi=175,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    tab,stats=aggregate(a.data)
    draw(tab,a.out)
    a.summary.write_text(json.dumps(dict(trajectories=tab,paired_terminal=stats),indent=2,sort_keys=True,allow_nan=False)+"\n")
