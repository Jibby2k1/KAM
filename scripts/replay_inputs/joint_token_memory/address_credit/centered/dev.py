"""Fit a centered selection coefficient on source-separated development rows."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from complement_model import Decoder, target_loss
from prepare import TARGETS,WINDOW,sha_file
from routing import CenteredCache,query_direction
from score_joint import intervene,signature
from train import SEEDS,inputs,read,write

COEFFICIENTS=(0.,.5,1.)
STATS=("tokens","loss","fixed_gate_loss","lexical_loss","hits","novel","gate","edits","edited_loss")


def split(dev):
    rng=np.random.default_rng(541577)
    row_order=rng.permutation(len(dev[0]))
    # Distinct hosts both within and across estimation and scoring.
    chosen={}
    for i in row_order:
        chosen.setdefault(str(dev[2][i]),int(i))
        if len(chosen)==160:
            break
    assert len(chosen)==160
    use=np.array(list(chosen.values()))
    return tuple(x[use[:32]] for x in dev),tuple(x[use[32:]] for x in dev)


def selector(weights,center,device):
    net=CenteredCache(weights.query.in_features,center,0.,False).to(device).eval()
    net.load_state_dict(weights.state_dict())
    return net


@torch.inference_mode()
def evaluate(net, cache, cohort, center, sham, smoke=False):
    directions={"mean":center,**{f"sham_{i}":x for i,x in enumerate(sham)}}
    configurations=[("dot",0.,False,"mean")]
    for direction in directions:
        for strength in COEFFICIENTS[1:]:
            for use in (False,True):
                label="selection_rating" if use else "selection"
                configurations.append((f"{direction}/{label}/{strength}",strength,use,direction))
    raw,bank,groups=cohort
    if smoke:
        raw,bank,groups=raw[:4],bank[:4],groups[:4]
    accum={key:{} for key,*_ in configurations}
    for lo in range(0,len(raw),4):
        x,b=raw[lo:lo+4].long(),bank[lo:lo+4].long()
        y=x[:,-TARGETS:]
        with torch.autocast(x.device.type,dtype=torch.bfloat16):
            seq=net.embed(x[:,-257:-1])+net.position[WINDOW-257:WINDOW-1]
            states=net.norm(net.decoder(seq)[:,-TARGETS:])
            lp=F.linear(states,net.embed.weight).float().log_softmax(-1)
            original=net.memory(x,net.embed,states,lp,b,"dot")
            if lo==0:
                direct,info=net(x,b)
                torch.testing.assert_close(lp,direct,rtol=0,atol=0)
                assert all(torch.equal(v,info[k]) for k,v in original.items())
            for name,slope,rating,direction in configurations:
                cache.slope,cache.center_rating=slope,rating
                cache.center.copy_(directions[direction])
                r=cache(x,net.embed,states,lp,b,"dot")
                loss,_,lexical,novel=target_loss(lp,r,y)
                fixed=target_loss(lp,dict(r,gate=original["gate"]),y)[0]
                if not slope:
                    assert all(torch.equal(v,r[k]) for k,v in original.items())
                    torch.testing.assert_close(loss,fixed,rtol=0,atol=0)
                did,effect=intervene(r,lp,y)
                hit=(r["new"]==y[...,None]).any(-1)
                table=torch.stack((torch.ones_like(loss),loss,fixed,lexical,hit,novel,
                                   r["gate"],did,effect),-1).double().sum(1)
                for g,row in zip(groups[lo:lo+4],table.cpu().numpy(),strict=True):
                    accum[name][str(g)]=row.tolist()
    return {k:dict(sorted(v.items())) for k,v in accum.items()}


def run(root,prior,seed,smoke):
    sealed=root/"SEALED.json"
    assert signature(root,prior)==read(sealed)
    device=torch.device("cuda")
    initial=read(root/"runs"/f"{seed}-dot.json")
    checkpoint=root/"runs"/f"{seed}-dot-{initial['selected']}.pt"
    assert sha_file(checkpoint)==initial["ages"][initial["selected"]]["sha256"]
    net=Decoder("dot",seed).to(device).eval()
    net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    mean_rows,dev=split(inputs(prior/"tape",prior/"bank","validation",device))
    assert set(mean_rows[2]).isdisjoint(dev[2])
    center=query_direction(net,mean_rows[0])
    generator=torch.Generator().manual_seed(218721)
    sham=F.normalize(torch.randn((4,len(center)),generator=generator),dim=-1).to(device)*center.norm()
    cache=selector(net.memory,center,device)
    table=evaluate(net,cache,dev,center,sham,smoke)
    out=root/"centered"/("smoke" if smoke else "dev")
    out.mkdir(exist_ok=True)
    write(out/f"{seed}.json",dict(seed=seed,stats=STATS,results=table,mean_groups=list(map(str,mean_rows[2])),
             dev_groups=list(map(str,dev[2])),center=center.tolist(),sham=sham.tolist(),
             split_sha=hashlib.sha256("\n".join(map(str,[*mean_rows[2],*dev[2]])).encode()).hexdigest(),
             seal=sha_file(sealed),protocol=sha_file(root/"centered"/"PROTOCOL.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.seed,a.smoke)
