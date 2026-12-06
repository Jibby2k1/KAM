"""Train paired nested cache heads and score support-preserving mixtures."""
import argparse
from dataclasses import dataclass
import json
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from native_tape import sha,write

SEEDS=(942661,942673,942707)
STEPS=(0,32,128,384)
BATCH=1024
CEILING=.95
MODES=("scalar","affine","product","affine_rank","product_rank")
REGIMES=("free","preserve")
FEATURES=("bias","support_mass","largest_emitted_probability","mean_depth","agreement","distant_share",
          "depth_times_peak","disagreement_times_distant_share")


@dataclass
class Batch:
    p: torch.Tensor
    support: torch.Tensor
    rank: torch.Tensor
    logits: torch.Tensor
    gate: torch.Tensor
    values: torch.Tensor
    gold: torch.Tensor
    valid: torch.Tensor
    far: torch.Tensor
    active: torch.Tensor
    depth: torch.Tensor
    near_hit: torch.Tensor
    far_hit: torch.Tensor
    docs: torch.Tensor

    def select(self, index):
        return Batch(**{k:v[index] for k,v in vars(self).items()})


def get(root,stage,role):
    source=root/f"{stage}-features.json"
    info=json.loads(source.read_text())
    arr=root/f"{role}.npz"
    assert sha(arr)==info["roles"][role]["sha256"]
    with np.load(arr,allow_pickle=False) as a:
        values={k:torch.from_numpy(a[k]) for k in Batch.__annotations__}
        values["depth"]=values["depth"].to(torch.int16)
        b=Batch(**values)
    return b,sha(source)


class Read(nn.Module):
    def __init__(self,mode):
        super().__init__()
        n=8 if mode.startswith("product") else 6
        self.gate=nn.Parameter(torch.zeros(n))
        self.weights=nn.Parameter(torch.zeros(5)) if mode.endswith("rank") else None

    def forward(self,data):
        dynamic=(data.gate[:,:len(self.gate)]*self.gate).sum(1)
        mix=CEILING*torch.sigmoid(dynamic+np.log(.10/(CEILING-.10)))
        return mix*data.active, record_mix(data,self.weights)


def record_mix(data,weights=None):
    logits=data.logits
    if weights is not None:
        logits=logits+(data.rank*weights).sum(2)
    vote=logits.masked_fill(~data.valid,-1e9).softmax(1).double()
    return vote*data.valid


def mixture(data,gate,c,regime):
    if regime=="preserve":
        p=data.p+gate*(data.support*c-data.p)
        return torch.where(data.gold.any(1),p,data.p)
    return data.p+gate*(c-data.p)


def contribution(data):
    return (record_mix(data)*data.gold).sum(1)


def tune(data,regime):
    c=contribution(data)
    sel=data.active if regime=="free" else data.gold.any(1)
    p=data.p[sel].numpy()
    u=(c if regime=="free" else data.support*c)[sel].numpy()-p
    if not len(p):
        return 0.
    def slope(a):
        return float(np.mean(-u/(p+a*u)))
    if slope(0)>=0:
        return 0.
    if slope(CEILING)<=0:
        return CEILING
    lo,hi=0.,CEILING
    for _ in range(44):
        mid=(lo+hi)/2
        if slope(mid)<0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def rank_loss(data,gate,vote,regime):
    c=(vote*data.gold).sum(1)
    return -mixture(data,gate,c,regime).log()


def view(net,mode,data,scalar=0.):
    if net is None:
        return torch.full_like(data.p,scalar)*data.active, record_mix(data)
    return net(data)


@torch.inference_mode()
def snapshot(net,mode,data,regime):
    g,w=view(net,mode,data)
    loss=rank_loss(data,g,w,regime)
    miss=~data.gold.any(1)
    return dict(nll=float(loss.mean()),gate=float(g.mean()),miss_nll=float(loss[miss].mean()),
                hit_nll=float(loss[~miss].mean()),
                beta=net.gate.tolist(),rank=[] if net.weights is None else net.weights.tolist())


def fit(features,out,regime,seed):
    data,lock=get(features,"fit","fit")
    cal,again=get(features,"fit","cal")
    assert lock==again
    rng=np.random.default_rng(seed)
    articles=np.unique(data.docs.numpy())
    assert len(articles)==40 and not set(articles)&set(cal.docs.unique().tolist())
    selected=np.sort(rng.choice(articles,32,replace=False))
    indices=np.flatnonzero(np.isin(data.docs.numpy(),selected))
    order=rng.choice(indices,size=(STEPS[-1],BATCH),replace=True)
    scalar=tune(cal,regime)
    fit_report={}
    for mode in MODES[1:]:
        net=Read(mode)
        opt=torch.optim.AdamW(net.parameters(),lr=.025,weight_decay=.001)
        trace={}
        start=perf_counter()
        for i in range(STEPS[-1]+1):
            if i in STEPS:
                trace[str(i)]=snapshot(net,mode,cal,regime)
            if i==STEPS[-1]:
                break
            sample=data.select(order[i])
            opt.zero_grad(set_to_none=True)
            g,w=net(sample)
            loss=rank_loss(sample,g,w,regime).mean()
            loss.backward()
            opt.step()
        age=min(STEPS,key=lambda j:trace[str(j)]["nll"])
        fit_report[mode]=dict(selected=age,trace=trace,seconds=perf_counter()-start)
    scalar_score=rank_loss(cal,torch.full_like(cal.p,scalar)*cal.active,record_mix(cal),regime)
    write(out/f"fit-{regime}-{seed}.json",dict(seed=seed,regime=regime,feature_sha=lock,
          chosen_article_count=len(selected),order_sha=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
          modes=fit_report,scalar=scalar,scalar_nll=float(scalar_score.mean())))


@torch.inference_mode()
def assess(data,g,w,regime):
    p=data.p
    hit=data.gold.any(1)
    mass=(w*data.gold).sum(1)
    pred=mixture(data,g,mass,regime)
    near,far=data.near_hit,data.far_hit
    wrong_slots=data.far&data.valid&~data.gold
    dest_index=wrong_slots.long().argmax(dim=1,keepdim=True)
    dest_byte=data.values.gather(1,dest_index)
    sham_donor=wrong_slots&(data.values!=dest_byte)
    cut_donor=data.far&data.gold
    cut_total=(w*cut_donor).sum(1)
    sham_total=(w*sham_donor).sum(1)
    dose=torch.minimum(cut_total,sham_total)
    paired=dose>0
    coeff=g*(data.support if regime=="preserve" else 1.)

    def transport(donor,total,restore=False):
        taken=w*donor*(dose/total.clamp_min(1e-30))[:,None]
        moved=taken.sum(1)
        gold_kept=((w-taken)*data.gold).sum(1)
        # Both edits transfer probability to a wrong byte inside the frozen S.
        # Restoration returns each portion to its original record.
        gold_received=(taken*data.gold).sum(1) if restore else moved*(data.gold.gather(1,dest_index)[:,0])
        return mixture(data,g,gold_kept+gold_received,regime)

    removal=transport(cut_donor,cut_total)
    sham=transport(sham_donor,sham_total)
    restored=transport(cut_donor,cut_total,restore=True)
    cost=-(removal/pred).log()
    sham_cost=-(sham/pred).log()
    restore_cost=-(restored/pred).log()
    oracle_mass=torch.where(hit,torch.ones_like(p),torch.zeros_like(p))
    pure=mixture(data,torch.full_like(p,CEILING)*data.active,oracle_mass,regime)
    oracle_prob=torch.maximum(p,pure)
    fixed_oracle=torch.maximum(p,mixture(data,torch.full_like(p,CEILING)*data.active,mass,regime))
    assert torch.isfinite(pred).all() and (pred>0).all() and (removal>0).all()
    assert restore_cost.abs().max()<1e-12
    if regime=="preserve":
        torch.testing.assert_close(p[~hit],pred[~hit],rtol=0,atol=0)
    strata=dict(all=torch.ones_like(hit),hit=hit,active_miss=data.active&~hit,inactive=~data.active,
                far_only=far&~near,near_only=near&~far,both=near&far,deep=data.depth>=4,paired=paired)
    cols=("n","loss","base","gate","effective_transport","cut","sham","restoration","oracle","vote_oracle")
    v=torch.stack((torch.ones_like(p),-pred.log(),-p.log(),g,coeff,cost,sham_cost,restore_cost,
                   -oracle_prob.log(),-fixed_oracle.log()),1)
    block=torch.stack([v*flag[:,None] for flag in strata.values()],1).reshape(len(p),-1)
    ids,ix=torch.unique(data.docs,sorted=True,return_inverse=True)
    values=torch.zeros((len(ids),block.shape[1]),dtype=torch.double)
    values.index_add_(0,ix,block)
    cells=values.reshape(len(ids),len(strata),len(cols)).tolist()
    return dict(groups=dict(zip(map(str,ids.tolist()),cells,strict=True)),strata=list(strata),metrics=cols,
                max_sham=float(sham_cost.abs().max()),max_restore=float(restore_cost.abs().max()),
                max_miss_difference=float((p[~hit]-pred[~hit]).abs().max()))


def held(features,out,regime,seed):
    proto=json.loads((out/"SEAL.json").read_text())
    report=out/f"fit-{regime}-{seed}.json"
    assert sha(report)==proto["fit"][report.name]
    fit=json.loads(report.read_text())
    assert proto["fit_features"]==fit["feature_sha"]
    result={}
    for role in ("book","crec"):
        data,held_sha=get(features,"held",role)
        assert held_sha==proto["held_features"]
        models={}
        for mode in ("base",*MODES):
            if mode in ("base","scalar"):
                g,w=view(None,mode,data,0. if mode=="base" else fit["scalar"])
            else:
                row=fit["modes"][mode]
                info=row["trace"][str(row["selected"])]
                net=Read(mode).eval()
                with torch.no_grad():
                    net.gate.copy_(torch.tensor(info["beta"]))
                    if net.weights is not None:
                        net.weights.copy_(torch.tensor(info["rank"]))
                    g,w=net(data)
            models[mode]=assess(data,g,w,regime)
        result[role]=models
    write(out/f"held-{regime}-{seed}.json",dict(seed=seed,regime=regime,seal=sha(out/"SEAL.json"),
                                               source=held_sha,result=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","held"))
    p.add_argument("features",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("regime",choices=REGIMES)
    p.add_argument("seed",type=int,choices=SEEDS)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True,exist_ok=True)
    (fit if args.stage=="fit" else held)(args.features,args.output,args.regime,args.seed)
