"""Train a whole-pool address objective without modifying the inference model."""
import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from complement_model import Decoder,target_loss
from joint_train import AGES,BATCH,assess
from prepare import TARGETS,WINDOW,sha_file
from train import SEEDS,hash_body,inputs,vocab_bytes,write


ARMS=("positive","sham")
STRENGTH=.10


def rotate(gold):
    t=torch.arange(WINDOW-TARGETS,WINDOW,device=gold.device)[:,None]
    loc=torch.arange(1,WINDOW-1,device=gold.device)[None]
    near=t-128
    far_len=near-1
    old=1+(loc-1+far_len//2)%far_len
    recent=near+(loc-near+64)%128
    source=torch.where(loc<near,old,recent).expand(gold.shape[0],-1,-1)
    return gold.gather(-1,source-1)&(loc<t)


def objective(q,k,raw,bank,y,arm):
    t=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)[:,None]
    pos=torch.arange(1,WINDOW-1,device=raw.device)[None]
    candidates=raw[:,1:-1]
    eligible=pos<t
    truth=(candidates[:,None]==y[...,None])&eligible
    old,depth=bank.unbind(-1)
    stored=raw.gather(1,old.flatten(1)).view_as(old)
    hit=((stored==y[...,None])&(depth>0)).any(-1)
    train=truth.any(-1)&~hit
    taught=truth if arm=="positive" else rotate(truth)
    logits=10*torch.bmm(F.normalize(q.float(),dim=-1),F.normalize(k.float(),dim=-1).transpose(1,2)).float()
    all_=logits.masked_fill(~eligible,-1e9).logsumexp(-1)
    chosen=logits.masked_fill(~taught,-1e9).logsumexp(-1)
    obj=torch.where(train,all_-chosen,0.).sum()/train.sum().clamp_min(1)
    return obj,train.sum(),((taught&truth)&train[...,None]).sum(),(taught&train[...,None]).sum()


def run(prior,root,seed,arm,smoke):
    train=inputs(prior/"tape",prior/"bank","train","cuda")
    validate=inputs(prior/"tape",prior/"bank","validation","cuda")
    selection=np.random.default_rng(771221).permutation(len(validate[0]))[:16 if smoke else 192]
    dev=tuple(v[selection] for v in validate)
    bytes_=vocab_bytes(prior/"tokenizer.json","cuda")
    ages=(0,3) if smoke else AGES
    schedule=np.random.default_rng(seed).permutation(len(train[0]))[:ages[-1]*BATCH]
    assert len(schedule)==ages[-1]*BATCH
    net=Decoder("dot",seed).cuda()
    initial=hash_body(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
    out=root/"auxiliary"/("smoke" if smoke else "runs")
    out.mkdir(exist_ok=True)
    captures={}
    handleq=net.memory.query.register_forward_hook(lambda _,x,y: captures.update(query=y))
    handlek=net.memory.key.register_forward_hook(lambda _,x,y: captures.update(key=y))
    state={}
    totals=torch.zeros(3,device="cuda",dtype=torch.int64)
    spent=0.
    for step in range(ages[-1]+1):
        if step in ages:
            net.eval()
            measured=assess(net,dev,bytes_)
            path=out/f"{seed}-{arm}-{step}.pt"
            torch.save(net.state_dict(),path)
            state[str(step)]=dict(dev=measured,hash=sha_file(path),elapsed=spent,
                    exposures=step*BATCH*TARGETS,aux_counts=totals.cpu().tolist())
        if step==ages[-1]:
            break
        net.train()
        opt.param_groups[0]["lr"]=.001*min(1.,(step+1)/64)*(.15+.85*(1+math.cos(math.pi*step/AGES[-1]))/2)
        sel=schedule[step*BATCH:(step+1)*BATCH]
        raw,bank=train[0][sel].long(),train[1][sel].long()
        y=raw[:,-TARGETS:]
        torch.cuda.synchronize()
        time=perf_counter()
        captures.clear()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lp,r=net(raw,bank)
            nll=target_loss(lp,r,y)[0].mean()
            extra,*counts=objective(captures["query"],captures["key"],raw,bank,y,arm)
            loss=nll+STRENGTH*extra
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        totals+=torch.stack(counts)
        torch.cuda.synchronize()
        spent+=perf_counter()-time
    handleq.remove()
    handlek.remove()
    write(out/f"{seed}-{arm}.json",dict(seed=seed,arm=arm,initial=initial,
        schedule=hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest(),geometry="dot",
        protocol=sha_file(root/"auxiliary"/"PROTOCOL.md"),stages=state))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("prior",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("seed",choices=SEEDS,type=int)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.root,a.seed,a.arm,a.smoke)
