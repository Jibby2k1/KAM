"""Fit matching short and wide dense references on the same token exposures."""
import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from joint_train import AGES, BATCH
from model import Model
from prepare import TARGETS, WINDOW, sha_file
from train import SEEDS, assess, hash_body, inputs, vocab_bytes, write


def fit(prior,study,mode,seed):
    gpu=torch.device("cuda")
    tokens,bank,_=inputs(prior/"tape",prior/"bank","train",gpu)
    val=inputs(prior/"tape",prior/"bank","validation",gpu)
    order=np.random.default_rng(seed).permutation(len(tokens))[:AGES[-1]*BATCH]
    assert len(order)==AGES[-1]*BATCH
    idx=torch.as_tensor(order,device=gpu)
    val_idx=np.random.default_rng(771221).permutation(len(val[0]))[:192]
    dev=tuple(x[val_idx] for x in val)
    bytes_=vocab_bytes(prior/"tokenizer.json",gpu)
    model=Model(mode,seed).to(gpu)
    initial=hash_body(model)
    count=sum(p.numel() for p in model.parameters())
    optim=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
    folder=study/"dense"
    folder.mkdir(exist_ok=True)
    snapshots={}
    spent=0.
    for step in range(AGES[-1]+1):
        if step in AGES:
            row=assess(model,dev,bytes_)
            ckpt=folder/f"{seed}-{mode}-{step}.pt"
            torch.save(model.state_dict(),ckpt)
            snapshots[str(step)]=dict(sha256=sha_file(ckpt),dev=row,exposures=step*BATCH*TARGETS,
                    duration=spent,peak=torch.cuda.max_memory_allocated(gpu))
        if step==AGES[-1]:
            break
        model.train()
        optim.param_groups[0]["lr"]=.001*min(1.,(step+1)/64)*(.15+.85*(1+math.cos(math.pi*step/AGES[-1]))/2)
        take=idx[step*BATCH:(step+1)*BATCH]
        raw=tokens[take].long()
        current=bank[take].long()
        torch.cuda.synchronize()
        start=perf_counter()
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lp,_=model(raw,current)
            loss=-lp.gather(-1,raw[:,-TARGETS:,None]).mean()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        torch.cuda.synchronize()
        spent+=perf_counter()-start
    write(folder/f"{seed}-{mode}.json",dict(seed=seed,arm=mode,initial=initial,parameters=count,
          token_window=(WINDOW-1 if mode=="wide" else 256),
          ages=snapshots,selected=min(snapshots,key=lambda a:snapshots[a]["dev"]["nll"]),
          exposure_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
          tape=sha_file(prior/"tape"/"receipt.json"),bank=sha_file(prior/"bank"/"receipt.json"),
          protocol=sha_file(study/"transfer"/"PROTOCOL.md"),gpu=torch.cuda.get_device_name(),
          torch=torch.__version__))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("prior",type=Path)
    p.add_argument("study",type=Path)
    p.add_argument("arm",choices=("short","wide"))
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(a.prior,a.study,a.arm,a.seed)
