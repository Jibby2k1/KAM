"""Trace hard retrieval boundary and unit-vector geometry after address credit."""
import argparse
from pathlib import Path

import numpy as np
import torch

from angular import axes,cka,project,transform
from complement_model import Decoder
from prepare import TARGETS,WINDOW,sha_file
from score_address import ARMS,signature_aux
from shared_direction import directions
from train import SEEDS,inputs,read,write

STEPS=(0,64,256,512,1024)
COLUMNS=("opportunity","short_hit","finite_gap","positive_gap","boundary_tie","guaranteed","gap_sum")


@torch.inference_mode()
def boundary(net,raw,bank):
    q,k=directions(net,raw)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        s=torch.bmm(q,k.transpose(1,2)).float()
    t=torch.arange(WINDOW-TARGETS,WINDOW)[None,:,None]
    key_pos=torch.arange(1,WINDOW-1)[None,None,:]
    age=t-key_pos
    correct=raw[:,None,1:-1]==raw[:,-TARGETS:,None]
    x,depth=bank.unbind(-1)
    row=torch.arange(len(raw))[:,None,None]
    missing=~((raw[row,x]==raw[:,-TARGETS:,None])&(depth>0)).any(-1)
    out=[]
    for budget,eligible in ((16,(age>0)&(age<=128)),(8,age>128)):
        pos=correct&eligible
        neg=~correct&eligible
        chance=pos.any(-1)&missing
        best=s.masked_fill(~pos,-torch.inf).amax(-1)
        wrong=s.masked_fill(~neg,-torch.inf).topk(budget,dim=-1).values[...,-1]
        certain=chance&~torch.isfinite(wrong)
        finite=chance&~certain
        signed=best-wrong
        hit=correct.gather(-1,s.masked_fill(~eligible,-torch.inf).topk(budget,dim=-1).indices).any(-1)&chance
        above=finite&(signed>0)
        tied=finite&(signed==0)
        assert torch.all(~(above|certain)|hit)
        assert torch.all(~hit|(above|tied|certain))
        v=torch.stack((chance,hit,finite,above,tied,certain,torch.where(finite,signed,0.)),dim=-1)
        out.append(v.double().sum(1).cpu().numpy())
    return out


def paths(root,seed,arm,step):
    prefix=root/("runs" if arm=="dot" else "auxiliary/runs")
    desc=read(prefix/f"{seed}-{arm}.json")
    log=desc["ages" if arm=="dot" else "stages"][str(step)]
    cp=prefix/f"{seed}-{arm}-{step}.pt"
    assert sha_file(cp)==log["sha256" if arm=="dot" else "hash"]
    return cp


def run(root,prior,arm,seed):
    lock=root/"auxiliary"/"SEALED.json"
    assert read(lock)==signature_aux(root,prior)
    probe=inputs(prior/"tape",prior/"bank","test",torch.device("cpu"))
    picked=np.random.default_rng(625001).permutation(len(probe[0]))[:32]
    raw,banks,groups=[a[picked] for a in probe]
    assert len(set(groups))==32
    subset=np.sort(np.random.default_rng(625071).choice(len(raw)*TARGETS,768,replace=False))
    net=Decoder("dot",seed).eval()
    base=Decoder("dot",seed).eval()
    base.load_state_dict(torch.load(paths(root,seed,"dot",0),map_location="cpu",weights_only=True))
    results={}
    start={}
    for step in STEPS:
        net.load_state_dict(torch.load(paths(root,seed,arm,step),map_location="cpu",weights_only=True))
        if step==0:
            assert all(torch.equal(a,v) for a,v in zip(net.state_dict().values(),base.state_dict().values(),strict=True))
        stats=[boundary(net,raw[i:i+4].long(),banks[i:i+4].long()) for i in range(0,len(raw),4)]
        g={k:{str(name):r.tolist() for name,r in zip(groups,np.concatenate([a[i] for a in stats]),strict=True)}
           for i,k in enumerate(("near","far"))}
        captures=[project(net,raw[i:i+4].long()) for i in range(0,len(raw),4)]
        v={}
        for kind in ("query","key"):
            z=transform(np.concatenate([r[kind] for r in captures])[subset],"direction")
            if step==0:
                start[kind]=z
            v[kind]=dict(dimension=axes(z)[0],mean_length=float(np.linalg.norm(z.mean(0))),
                         alignment=cka(start[kind],z))
        results[str(step)]=dict(boundary=g,geometry=v)
    out=root/"auxiliary"/"rank_geometry"
    out.mkdir(exist_ok=True)
    write(out/f"{seed}-{arm}.json",dict(arm=arm,seed=seed,ages=results,columns=COLUMNS,
         seal=sha_file(lock),protocol=sha_file(root/"auxiliary"/"RANK_GEOMETRY.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.arm,a.seed)
