"""Summarize candidate-membership odds and ranking conditional on membership."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from native_tape import sha,write
from strong_gate import REGIMES,SEEDS,Read,get,mixture


def read(p):
    return json.loads(p.read_text())


@torch.inference_mode()
def measure(data, gate, weights, regime):
    hit=data.gold.any(1)
    p=data.p
    before=data.support
    q=mixture(data,gate,(weights*data.gold).sum(1),regime)
    after=before if regime=="preserve" else before+gate*(1-before)
    membership=torch.zeros_like(p)
    if regime=="free":
        # Factor the complement ratio before taking its log. Subtracting a
        # rounded Q(S) from one loses precision when P(S) is very near one.
        g=gate.double()
        membership=torch.log1p(-g)
        membership[hit]=torch.log1p(g[hit]*(1-before[hit])/before[hit])
    gain=(q/p).log()
    conditional=gain-membership
    torch.testing.assert_close(conditional[~hit],torch.zeros_like(conditional[~hit]),rtol=0,atol=1e-12)
    brier=-(after-hit.double()).square()+(before-hit.double()).square()
    cols=torch.stack((torch.ones_like(p),gain,membership,conditional,brier,before,after,hit.double()),1)
    report={}
    for d in data.docs.unique().tolist():
        doc=data.docs==d
        selectors=(doc,doc&hit,doc&~hit&data.active,doc&~data.active)
        report[str(d)]=torch.stack([cols[mask].sum(0) for mask in selectors]).tolist()
    bins={}
    for key,prob in (("before",before),("after",after)):
        index=torch.clamp((prob*10).long(),0,9)
        bins[key]=torch.stack([torch.stack((mask.sum().double(),prob[mask].sum(),hit[mask].sum().double()))
                              for i in range(10) for mask in (index==i,)]).tolist()
    return dict(groups=report,bins=bins)


def summarize(group):
    docs=sorted(group[0]["groups"],key=int)
    assert all(sorted(g["groups"],key=int)==docs for g in group)
    table=np.array([[g["groups"][d] for d in docs] for g in group])
    rng=np.random.default_rng(142738)
    sample=rng.integers(len(docs),size=(20000,len(docs)))
    result={}
    for i,category in enumerate(("all","hit","active_miss","inactive")):
        z=table[:,:,i,:]
        assert np.array_equal(z[0,:,0],z[1,:,0]) and np.array_equal(z[1,:,0],z[2,:,0])
        if z.sum(axis=(0,1))[0]==0:
            continue
        s=z[:,sample,:].sum(2).mean(0)
        s=s[s[:,0]>0]
        pooled=z.sum((0,1))
        result[category]=dict(targets=int(pooled[0]/len(group)),
                              entries={key:dict(mean=float(pooled[j]/pooled[0]),
                                                interval=np.quantile(s[:,j]/s[:,0],[.025,.975]).tolist())
                                       for j,key in enumerate(("n","gain","membership","conditional","brier_saved",
                                                               "base_support_mass","new_support_mass","hit_rate")) if j})
    bins={k:np.asarray([g["bins"][k] for g in group]).sum(0).tolist() for k in ("before","after")}
    return dict(strata=result,bins=bins)


def run(features,run,out):
    q=read(run/"SEAL.json")
    product={}
    for role in ("book","crec"):
        b,lock=get(features,"held",role)
        assert lock==q["held_features"]
        product[role]={}
        for regime in REGIMES:
            group=[]
            for seed in SEEDS:
                path=run/f"fit-{regime}-{seed}.json"
                assert sha(path)==q["fit"][path.name]
                d=read(path)["modes"]["affine_rank"]
                info=d["trace"][str(d["selected"])]
                net=Read("affine_rank").eval()
                with torch.no_grad():
                    net.gate.copy_(torch.tensor(info["beta"]))
                    net.weights.copy_(torch.tensor(info["rank"]))
                    g,w=net(b)
                group.append(measure(b,g,w,regime))
            product[role][regime]=summarize(group)
    write(out,dict(seal=sha(run/"SEAL.json"),results=product))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("features","run","output"):
        p.add_argument(f,type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.features,a.run,a.output)
