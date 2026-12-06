"""Train equal-width frozen-state writes with dev-only checkpoint selection."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from prepare import sha_file
from readout import BOUND, SEEDS, read, write


ARMS=("adaptive","query","identity","context","reconstruction")
AGES=(0,128,512,1024)
HELD=("fresh","test","book","fr")
BATCH=512


def load(root, role, device):
    folder=root/"features"
    stamp=read(folder/f"{role}.json")
    assert sha_file(folder/f"{role}.npz")==stamp["sha256"]
    out={}
    with np.load(folder/f"{role}.npz",allow_pickle=False) as f:
        for key in f.files:
            data=f[key]
            if key=="group":
                out[key]=data
                continue
            dtype=torch.int64 if key=="menu" else torch.bool if data.dtype==bool else torch.float32
            out[key]=torch.as_tensor(data,device=device,dtype=dtype)
    return out


def minibatch(d,k):
    return {name:value[k] for name,value in d.items() if name!="group"}


def donor(d,arm):
    return d["query"] if arm=="query" else d["identity"] if arm in ("identity","adaptive") else d["source"]


class Write(nn.Module):
    def __init__(self, width, scale):
        super().__init__()
        self.register_buffer("scale",scale)
        self.write=nn.Linear(2*width,width,bias=False)
        self.gate=nn.Linear(3*width+3,1)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias,np.log(.025 / (BOUND-.025)))

    def forward(self,d,dec,arm,override=None):
        q=d["query"]
        v=donor(d,arm) if override is None else override
        q,v=q/self.scale[0],v/self.scale[1]
        a=BOUND*self.gate(torch.cat((q,v,q*v,d["statistics"]),-1)).squeeze(-1).sigmoid()
        a=a*d["active"]
        delta=self.write(torch.cat((q,v),-1))*self.scale[0]
        if arm=="adaptive":
            dist=lexical(d)
        else:
            change=torch.bmm(dec[d["menu"]],delta.unsqueeze(-1)).squeeze(-1)
            dist=(d["menu_lp"]+change).masked_fill(~d["menu_valid"],-torch.inf).softmax(-1)
        p=mixture(d,dist,a)
        return p,a,delta


def lexical(d):
    return d["vote"]/d["vote"].sum(-1,keepdim=True).clamp_min(1e-12)


def mixture(d,w,a):
    return (1-a)*d["local"].exp()+a*(w*d["menu_gold"]).sum(-1)


@torch.inference_mode()
def val(model,dec,role,arm):
    agg=0.
    for idx in torch.arange(len(role["local"]),device=dec.device).split(1024):
        y,_,_=model(minibatch(role,idx),dec,arm)
        agg-=float(y.double().log().sum())
    return agg/len(role["local"])


def fit(root,seed):
    device="cuda"
    train=load(root,"train",device)
    valid=load(root,"validation",device)
    train_stamp=read(root/"features"/"train.json")
    decoder_path=root/"features"/"decoder.npy"
    assert sha_file(decoder_path)==train_stamp["decoder"]
    dec=torch.as_tensor(np.load(decoder_path,allow_pickle=False),device=device)
    rng=np.random.default_rng(seed)
    groups=np.unique(train["group"])
    chosen=rng.choice(groups,size=round(.75*len(groups)),replace=False)
    eligible=np.flatnonzero(np.isin(train["group"],chosen))
    schedule=rng.choice(eligible,size=(AGES[-1],BATCH),replace=True)
    schedule=torch.as_tensor(schedule,device=device)
    all_steps={}
    first=minibatch(train,schedule[:8].flatten())
    q_scale=first["query"].square().mean().sqrt().clamp_min(1e-5)
    for arm in ARMS:
        v_scale=donor(first,arm).square().mean().sqrt().clamp_min(1e-5)
        model=Write(dec.shape[1],torch.stack((q_scale,v_scale)).to(device)).to(device)
        torch.manual_seed(seed)
        with torch.no_grad():
            model.write.weight.normal_(std=.001)
            model.gate.weight.normal_(std=.001)
        optim=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        logs=[]
        sealed=None
        for age in range(AGES[-1]+1):
            if age in AGES:
                value=val(model,dec,valid,arm)
                logs.append(dict(age=age,dev_nll=value))
                if sealed is None or value<sealed["dev_nll"]:
                    sealed=dict(age=age,dev_nll=value,state={k:v.detach().cpu().tolist() for k,v in model.state_dict().items()})
            if age==AGES[-1]:
                break
            d=minibatch(train,schedule[age])
            y,_,delta=model(d,dec,arm)
            loss=-y.log().mean()
            if arm=="reconstruction":
                loss=loss+.1*((delta-d["teacher"])/q_scale).square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
        sealed["trace"]=logs
        all_steps[arm]=sealed
    (root/"fits").mkdir(exist_ok=True)
    write(root/"fits"/f"{seed}.json",dict(seed=seed,groups=len(chosen),arms=all_steps,
           train=sha_file(root/"features"/"train.json"),validation=sha_file(root/"features"/"validation.json"),
           protocol=sha_file(root/"PROTOCOL.md"),decoder=sha_file(decoder_path)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    args=p.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(args.root,args.seed)
