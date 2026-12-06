"""Run matched joint pretraining and keep validation separate from scoring."""
import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from complement_model import ARMS,Decoder,target_loss
from prepare import TARGETS,WINDOW,sha_file
from train import SEEDS,hash_body,inputs,read,vocab_bytes,write


BATCH=8
AGES=(0,64,256,512,1024)


@torch.inference_mode()
def assess(model,pack,bytes_):
    tokens,bank,hosts=pack
    data={}
    for i in range(0,len(tokens),BATCH):
        raw,keys=tokens[i:i+BATCH].long(),bank[i:i+BATCH].long()
        y=raw[:,-TARGETS:]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lp,r=model(raw,keys)
            loss,base,lex,novel=target_loss(lp,r,y)
        assert torch.all((loss-base)<=.15001)
        hit=r["new"]==y[...,None]
        old=(r["old"]==y[...,None])&r["valid"]
        vals=torch.stack((torch.ones_like(loss),bytes_[y],loss,base,lex,novel,
                hit.any(-1),old.any(-1),r["gate"],r["old_alpha"]),-1).double().sum(1).cpu().numpy()
        for g,v in zip(hosts[i:i+BATCH],vals,strict=True):
            data.setdefault(str(g),np.zeros_like(v))[:]+=v
    a=np.stack(list(data.values())).sum(0)
    return dict(groups={k:v.tolist() for k,v in sorted(data.items())},targets=int(a[0]),
           loss=float(a[2]/a[0]),body_nll=float(a[3]/a[0]),lexical=float(a[4]/a[0]),
           bits_per_byte=float(a[2]/a[1]/math.log(2)),coverage=float(a[6]/a[0]),
           novel=float(a[5]/a[0]),mean_gate=float(a[8]/a[0]))


def fit(prior,study,arm,seed,smoke):
    device=torch.device("cuda")
    train=inputs(prior/"tape",prior/"bank","train",device)
    validation=inputs(prior/"tape",prior/"bank","validation",device)
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(train[0]))
    assert len(order)>=AGES[-1]*BATCH
    ages=(0,2) if smoke else AGES
    idx=torch.as_tensor(order[:ages[-1]*BATCH],device=device)
    take=np.random.default_rng(771221).permutation(len(validation[0]))[:16 if smoke else 192]
    dev=tuple(v[take] for v in validation)
    nbytes=vocab_bytes(prior/"tokenizer.json",device)
    model=Decoder(arm,seed).to(device)
    init=hash_body(model)
    parameters=sum(x.numel() for x in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
    artifact=study/("smoke" if smoke else "runs")
    artifact.mkdir(exist_ok=True)
    seals={}
    t=0.
    for step in range(ages[-1]+1):
        if step in ages:
            model.eval()
            row=assess(model,dev,nbytes)
            checkpoint=artifact/f"{seed}-{arm}-{step}.pt"
            torch.save(model.state_dict(),checkpoint)
            seals[str(step)]=dict(sha256=sha_file(checkpoint),dev=row,duration=t,
                 exposures=step*BATCH*TARGETS,peak=torch.cuda.max_memory_allocated(device))
        if step==ages[-1]:
            break
        model.train()
        opt.param_groups[0]["lr"]=.001*min(1.,(step+1)/64)*(.15+.85*(1+math.cos(math.pi*step/AGES[-1]))/2)
        take=idx[step*BATCH:(step+1)*BATCH]
        raw,keys=train[0][take].long(),train[1][take].long()
        torch.cuda.synchronize()
        now=perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lp,r=model(raw,keys)
            loss=target_loss(lp,r,raw[:,-TARGETS:])[0].mean()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        torch.cuda.synchronize()
        t+=perf_counter()-now
    chosen=min(seals,key=lambda age:seals[age]["dev"]["loss"])
    write(artifact/f"{seed}-{arm}.json",dict(arm=arm,seed=seed,initial=init,
          parameters=parameters,selected=chosen,ages=seals,
          exposure_sha256=hashlib.sha256(idx.cpu().numpy().astype("<i8").tobytes()).hexdigest(),
          tape=sha_file(prior/"tape"/"receipt.json"),bank=sha_file(prior/"bank"/"receipt.json"),
          protocol=sha_file(study/"PROTOCOL.md"),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
          window=WINDOW))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("prior",type=Path)
    p.add_argument("study",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(a.prior,a.study,a.arm,a.seed,a.smoke)
