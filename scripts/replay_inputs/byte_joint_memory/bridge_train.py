"""Matched ordinary byte-LM training with lexical and learned output read controls."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from byte_bank import candidates
from byte_model import build_body
from driver import read_tape
from memory_head import MODES, ByteMemory

SEEDS=(611479,611489,611521)
AGES=(0,32,128,512)
BATCH=32


class Model(nn.Module):
    def __init__(self, seed, mode):
        super().__init__()
        self.body=build_body(seed,"dot")
        self.read=ByteMemory(mode)

    def forward(self, inputs, labels, bank=None):
        return self.read(self.body(inputs),inputs,labels,bank)


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def atomic(path,obj):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")
    tmp.replace(path)


def hash_state(module):
    h=hashlib.sha256()
    for key,value in module.state_dict().items():
        h.update(key.encode()+b"\0")
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def score(net,rows,groups,device,max_batch=BATCH):
    net.eval()
    sums={}
    mode=net.read.mode
    for offset in range(0,len(rows),max_batch):
        part=rows[offset:offset+max_batch]
        gids=groups[offset:offset+max_batch]
        data=torch.as_tensor(part.astype(np.int64),device=device)
        x,y=data[:,:-1],data[:,1:]
        bank=candidates(x)
        eligible=(bank[0]==y[:,:,None])&(bank[2]>0)
        support=eligible.any(2)
        with torch.autocast(device.type,enabled=device.type=="cuda",dtype=torch.bfloat16):
            logits=net.body(x)
            losses=net.read(logits,x,y,bank=bank)
            local=ByteMemory("local")(logits,x,y)
        rowsums=torch.stack((losses.double().sum(1),local.double().sum(1),
                            (losses.double()*support).sum(1),support.sum(1)),dim=1).cpu().numpy()
        for g,(nll,frozen,supported,count) in zip(gids,rowsums):
            agg=sums.setdefault(int(g),[0,0.,0.,0.,0])
            agg[0]+=x.shape[1]
            agg[1]+=float(nll)
            agg[2]+=float(frozen)
            agg[3]+=float(supported)
            agg[4]+=int(count)
    table=[sums[k] for k in sorted(sums)]
    total=np.asarray(table).sum(0)
    return dict(groups=table,mode=mode,mean=float(total[1]/total[0]),
                base_readout=float(total[2]/total[0]),support=int(total[4]),targets=int(total[0]))


def fit(root,tape,seed,device,smoke=False):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    roles,digest=read_tape(tape,("train","validation"),smoke=smoke)
    train,_=roles["train"]
    valid,vg=roles["validation"]
    n_val=min(len(valid),768) if not smoke else min(len(valid),32)
    vid=np.sort(np.random.default_rng(256718).choice(len(valid),n_val,replace=False))
    order=np.random.default_rng(seed).permutation(len(train))
    ages=(0,1,3) if smoke else AGES
    assert len(order)>=ages[-1]*BATCH
    fits={}
    common=None
    for name in MODES:
        model=Model(seed,name).to(device)
        init=hash_state(model.body)
        if common is None:
            common=init
        assert init==common
        opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
        trace={}
        train_loss=[]
        seconds=0.
        for step in range(ages[-1]+1):
            if step in ages:
                info=score(model,valid[vid],vg[vid],device)
                info["trained_targets"]=step*BATCH*128
                info["score_weights"]=[] if model.read.correction is None else model.read.correction.detach().cpu().tolist()
                info["train_nll"]=sum(train_loss)/len(train_loss) if train_loss else None
                path=root/f"{seed}-{name}-{step}.pt"
                torch.save(model.state_dict(),path)
                info["sha256"]=file_sha(path)
                trace[str(step)]=info
            if step==ages[-1]:
                break
            model.train()
            rows=torch.as_tensor(train[order[step*BATCH:(step+1)*BATCH]].astype(np.int64),device=device)
            started=perf_counter()
            if device.type=="cuda":
                torch.cuda.synchronize()
                started=perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,enabled=device.type=="cuda",dtype=torch.bfloat16):
                loss=model(rows[:,:-1],rows[:,1:]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if device.type=="cuda":
                torch.cuda.synchronize()
            seconds+=perf_counter()-started
            train_loss.append(loss.detach().item())
        fits[name]=dict(ages=trace,train_seconds=seconds,parameters=sum(p.numel() for p in model.parameters()))
    atomic(root/f"fit-{seed}.json",dict(seed=seed,initial_body=common,mode_history=fits,tape=digest,
                                      order=hashlib.sha256(order[:ages[-1]*BATCH].astype("<i8").tobytes()).hexdigest()))


def test(root,tape,seed,device):
    receipt=json.loads((root/f"fit-{seed}.json").read_text())
    test_data,tape_hash=read_tape(tape,("test",))
    assert tape_hash==receipt["tape"]
    rows,groups=test_data["test"]
    result={}
    for name in MODES:
        age=AGES[-1]
        path=root/f"{seed}-{name}-{age}.pt"
        assert file_sha(path)==receipt["mode_history"][name]["ages"][str(age)]["sha256"]
        net=Model(seed,name).to(device)
        net.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        result[name]=score(net,rows,groups,device)
    atomic(root/f"test-{seed}.json",dict(seed=seed,missing_roles=[],tape=tape_hash,mode_scoring=result,
                                       fit_seal=file_sha(root/f"fit-{seed}.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","test","smoke"))
    p.add_argument("tape",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True)
    device=torch.device(a.device)
    if a.mode=="test":
        test(a.run,a.tape,a.seed,device)
    else:
        fit(a.run,a.tape,a.seed,device,smoke=a.mode=="smoke")
