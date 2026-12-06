"""Fit equal-width bounded candidate mixtures on frozen features."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from capture_complement import ARMS
from prepare import sha_file
from readout import BOUND,SEEDS,read,write


AGES=(0,128,512,1024)
GRID=(0.,.05,.1,.25,.5,1.)
BATCH=512


def load(root,role,device):
    p=root/"features"/f"{role}.npz"
    assert sha_file(p)==read(root/"features"/f"{role}.json")["sha256"]
    d={}
    with np.load(p,allow_pickle=False) as data:
        for k in data.files:
            x=data[k]
            if k=="group":
                d[k]=x
                continue
            dtype=torch.bool if x.dtype==np.bool_ else torch.int64 if k.endswith("_token") else torch.float32
            d[k]=torch.as_tensor(x,device=device,dtype=dtype)
    return d


def dose(p,w,gold):
    return (1-BOUND)*p+BOUND*(w*gold).sum(-1)


def blend(copy,expert,g):
    return copy+g*(expert-copy)


def features(d,arm,s):
    return (d[arm+"_x"],d[arm+"_gate"],d["local"].exp(),
            d[f"copy_{s}"].exp(),d[arm+"_gold"])


class Fusion(nn.Module):
    def __init__(self,center,scale):
        super().__init__()
        self.register_buffer("center",center)
        self.register_buffer("scale",scale)
        self.rate=nn.Linear(8,1)
        self.rank=nn.Linear(6,1,bias=False)
        nn.init.zeros_(self.rank.weight)
        nn.init.zeros_(self.rate.weight)
        nn.init.constant_(self.rate.bias,-4)

    def forward(self,x,features,p,copy,gold):
        score=10*x[...,0]+self.rank(x).squeeze(-1)
        vote=score.softmax(-1)
        gate=self.rate((features-self.center)/self.scale).squeeze(-1).sigmoid()
        expert=dose(p,vote,gold)
        return blend(copy,expert,gate),vote,gate


@torch.inference_mode()
def nll(model,inputs):
    pred,_,gate=model(*inputs)
    return float(-pred.double().log().mean()),float(gate.mean())


@torch.inference_mode()
def constant(inputs):
    x,_,p,copy,gold=inputs
    vote=(10*x[...,0]).softmax(-1)
    exp=dose(p,vote,gold)
    scores=[float(-blend(copy,exp,w).double().log().mean()) for w in GRID]
    index=int(np.argmin(scores))
    return dict(blend=GRID[index],nll=scores[index],trace=dict(zip(map(str,GRID),scores)))


def encode(net):
    return {k:v.detach().cpu().tolist() for k,v in net.state_dict().items()}


def fit(root,s):
    device="cuda"
    train=load(root,"train",device)
    valid=load(root,"validation",device)
    hosts=np.unique(train["group"])
    rng=np.random.default_rng(s)
    eligible=rng.choice(hosts,round(.75*len(hosts)),replace=False)
    target_idx=np.flatnonzero(np.isin(train["group"],eligible))
    schedule=torch.as_tensor(rng.choice(target_idx,size=(AGES[-1],BATCH),replace=True),device=device)
    result={}
    for arm in ARMS:
        inputs=features(train,arm,s)
        dev=features(valid,arm,s)
        gate=inputs[1][schedule[:8].flatten()]
        center=gate.mean(0)
        scale=gate.std(0,unbiased=False).clamp_min(.02)
        model=Fusion(center,scale).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.0001)
        baseline=float(-dev[3].double().log().mean())
        best=dict(age=-1,nll=baseline,mean_gate=0.,fit=None)
        trace=[]
        for i in range(AGES[-1]+1):
            if i in AGES:
                score,mass=nll(model,dev)
                trace.append(dict(age=i,nll=score,mean_gate=mass))
                if score < best["nll"]:
                    best=dict(age=i,nll=score,mean_gate=mass,fit=encode(model))
            if i==AGES[-1]:
                break
            row=tuple(x[schedule[i]] for x in inputs)
            q,_,_=model(*row)
            penalty=.0001*(model.rate.weight.square().mean()+model.rank.weight.square().mean())
            loss=-q.log().mean()+penalty
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        result[arm]=dict(selected=best,trace=trace,constant=constant(dev),baseline=baseline)
    out=root/"fits"
    out.mkdir(exist_ok=True)
    write(out/f"{s}.json",dict(seed=s,hosts=len(eligible),arms=result,
          train=sha_file(root/"features"/"train.json"),validation=sha_file(root/"features"/"validation.json"),
          protocol=sha_file(root/"PROTOCOL.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(a.root,a.seed)
