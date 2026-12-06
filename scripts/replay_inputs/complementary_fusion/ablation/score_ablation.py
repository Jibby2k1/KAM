"""A fixed-weight factorial for geometric weights and mixture authority."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fit_complement import blend,dose,features,load
from prepare import sha_file
from readout import SEEDS,read,write
from score_complement import as_model,signature
from state_score import intervals


def rotation(gate,ids):
    order=np.argsort(ids,kind="stable")
    cuts=np.flatnonzero(ids[order][1:]!=ids[order][:-1])+1
    out=np.empty(len(order),dtype=np.int64)
    for g in np.split(order,cuts):
        out[g]=np.roll(g,len(g)//2)
    return gate[torch.as_tensor(out,device=gate.device)]


@torch.inference_mode()
def panel(d,fits):
    _,ids=np.unique(d["group"],return_inverse=True)
    n=int(ids.max()+1)
    rng=np.random.default_rng(620887)
    b=rng.multinomial(n,np.full(n,1/n),size=10000).astype(np.float64)
    s=rng.multinomial(3,np.full(3,1/3),size=len(b))
    obs={}
    for seed in SEEDS:
        x,g,p,copy,gold=features(d,"dot",seed)
        row=fits[seed]["arms"]["dot"]["selected"]
        q0=dose(p,(10*x[...,0]).softmax(-1),gold)
        if row["fit"] is None:
            gate=torch.zeros_like(copy)
            q=q0
        else:
            model=as_model(row["fit"],p.device)
            full,w,gate=model(x,g,p,copy,gold)
            q=dose(p,w,gold)
            torch.testing.assert_close(full,blend(copy,q,gate),rtol=0,atol=0)
        mean=row["mean_gate"]
        values=dict(unchanged=blend(copy,q,gate),constant=blend(copy,q,mean),
             fixed_rank=blend(copy,q0,gate),fixed_both=blend(copy,q0,mean),
             rotated=blend(copy,q,rotation(gate,ids)),adaptive=copy)
        for k,v in values.items():
            obs.setdefault(k,[]).append(-v.double().log().cpu().numpy())
    obs={k:np.asarray(v) for k,v in obs.items()}
    active=np.ones(len(ids),dtype=bool)
    return dict(groups=n,targets=len(ids),nll={k:float(v.mean()) for k,v in obs.items()},
       gains={k:intervals(ids,b,s,v-obs["unchanged"],active) for k,v in obs.items() if k!="unchanged"})


def run(root,out):
    seal=root/"SEALED.json"
    assert signature(root)==read(seal)
    models={s:read(root/"fits"/f"{s}.json") for s in SEEDS}
    d={}
    for role in ("web","temporal"):
        d[role]=panel(load(root,role,"cuda"),models)
    write(out,dict(seal=sha_file(seal),panels=d))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.out)
