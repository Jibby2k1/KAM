"""Audit and visualize archived adapter intervention and logit geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SEEDS=(220517,220531,220549)
ARMS=("factorized","mixture","adapter_only")
LABELS=("Factorized","Matched mixture","Adapter only")
COLORS=("#177c70","#a45131","#536c8f")
DIMS=("observed_nll_change","first_order","curvature","relative_state_shift")
BG="#f7f8f4"
INK="#243a4b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def summarize(root):
    trace=root/"joint"
    direct={a:[] for a in ARMS}
    geo={a:[] for a in ARMS}
    sources={}
    for seed in SEEDS:
        original=trace/str(seed)/"receipt.json"
        fit=read(original)
        p=trace/"bypass"/f"{seed}.json"
        v=trace/"logit_curvature"/f"{seed}.json"
        counter,curves=read(p),read(v)
        assert (counter["seed"],curves["seed"],fit["seed"])==(seed,seed,seed)
        assert counter["record"]==curves["fit"]==digest(original)
        assert counter["code"]==digest(root/"trace_stronger_adapter.py")
        assert curves["code"]==digest(root/"trace_logit_curvature.py")
        assert counter["targets"]==curves["targets"]==16384
        assert curves["source"]=="archival-validation"
        sources[str(seed)]={"bypass":digest(p),"curvature":digest(v),"fit":digest(original)}
        for arm in ARMS:
            step=counter["scores"]["2"][arm]
            np.testing.assert_allclose(step["intact"],fit["history"][-1]["nll"][arm],
                                       rtol=0,atol=3e-7)
            initial=counter["scores"]["0"][arm]
            np.testing.assert_allclose(list(initial.values()),initial["intact"],rtol=0,atol=3e-7)
            direct[arm].append({key:step["intact"]-step[key] for key in
                               ("bypass_context","bypass_selector_state","bypass_both")})
            stages=[]
            for epoch,entry in enumerate(fit["history"]):
                result={k:curves["results"][str(epoch)][arm][k]["mean"] for k in DIMS}
                np.testing.assert_allclose(result["observed_nll_change"],
                                           result["first_order"]+result["curvature"],
                                           rtol=0,atol=1e-6)
                assert result["curvature"]>=-4e-6
                stages.append(result)
            geo[arm].append(stages)
    return dict(seeds=SEEDS,source="archival-validation",targets=16384,
                intervention=direct,geometry=geo,receipts=sources)


def plot(result,out):
    fig,(a,b)=plt.subplots(1,2,figsize=(11.7,4.7),facecolor=BG)
    fig.subplots_adjust(left=.095,right=.97,bottom=.25,top=.72,wspace=.27)
    fig.text(.06,.925,"Where did the adapter’s late loss come from?",weight="bold",fontsize=19,color=INK)
    fig.text(.06,.84,"SmolLM2-1.7B · archived validation · mean across three paired seeds",
             fontsize=10,color=INK)
    for ax in (a,b):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dce8e3")
        ax.set_axisbelow(True)
        ax.axhline(0,color="#8aa2a2",lw=.8)
    for i,(arm,title,color) in enumerate(zip(ARMS,LABELS,COLORS,strict=True)):
        for j,name in enumerate(("bypass_context","bypass_selector_state")):
            x=j+(i-1)*.23
            z=1000*np.array([r[name] for r in result["intervention"][arm]])
            a.bar(x,z.mean(),width=.18,color=color,alpha=.75,label=title if j==0 else None)
            a.scatter(x+np.array([-.04,0,.04]),z,color=color,s=12,zorder=3)
    a.set_xticks((0,1),labels=("Decoder logits","Selector query"))
    a.set_title("Improvement after bypassing the residual",fontsize=11,color=INK,weight="bold",loc="left")
    a.set_ylabel("NLL gain (millinats/token)")
    a.legend(frameon=False,loc="upper right",fontsize=8)
    keys=DIMS[:3]
    labels=("Total loss change","First-order term","Curvature")
    for i,(k,label,c) in enumerate(zip(keys,labels,COLORS,strict=True)):
        for j,arm in enumerate(ARMS):
            x=j+(i-1)*.23
            z=1000*np.array([v[-1][k] for v in result["geometry"][arm]])
            b.bar(x,z.mean(),width=.18,color=c,alpha=.75,label=label if j==0 else None)
            b.scatter(x+np.array([-.04,0,.04]),z,color=c,s=12,zorder=3)
    b.set_title("Final change in native logit loss",fontsize=11,color=INK,weight="bold",loc="left")
    b.set_xticks(range(3),labels=LABELS)
    b.set_ylabel("NLL change (millinats/token)")
    h, l=b.get_legend_handles_labels()
    b.legend(h,l,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.15),fontsize=8,ncols=2)
    fig.savefig(out,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    result=summarize(a.root)
    a.summary.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    plot(result,a.figure)
