"""Paired teacher-state fits with likelihood-based calibration on validation only."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from learn_capture import load_model
from prepare import sha_file
from readout import BOUND, SEEDS, read, write


ARMS=("query","identity","mean","ordered")
BASES=("pca","random")
AGES=(0,128,512,1024)
BUDGETS=(16384,49152,98304)
SCALES=(0.,.25,.5,1.,1.5)
WIDTH=128
BATCH=512
WRITE_BATCH=256


def load(root,role):
    path=root/"features"/f"{role}.npz"
    rc=read(root/"features"/f"{role}.json")
    assert rc["sha256"]==sha_file(path)
    fields={}
    with np.load(path,allow_pickle=False) as values:
        for k in values.files:
            v=values[k]
            if k=="group":
                fields[k]=v
                continue
            dt=torch.int64 if k=="y" else torch.bool if v.dtype==bool else torch.float32
            fields[k]=torch.as_tensor(v,dtype=dt,device="cuda")
    return fields


def x_fields(d,basis,arm,edit="base"):
    q=d[basis+"_q"]
    if arm=="query":
        assert edit=="base"
        return torch.cat((q,q.tanh(),q.square()),-1)
    if arm=="identity":
        a,b=d[basis+"_identity"],d[basis+"_idtrend"]
    else:
        a,b=d[basis+"_state"],d[basis+"_trend"]
        if edit=="same_token":
            a,b=d[basis+"_sham"],d[basis+"_shamtrend"]
        if edit=="reverse":
            b=-b
        if arm=="mean":
            b=a.square()
    return torch.cat((q,a,b),-1)


def distributions(base_lp,delta,dec,scale):
    proposal=(base_lp+scale*linear(delta,dec)).softmax(-1)
    return (1-BOUND)*base_lp.exp(),proposal


def projected_target(floor,r,y):
    # Newton from beta=1 on the convex sum of clipped linear pieces.
    # Renormalize the leftover mass after solving to keep the floor exact.
    beta=torch.ones_like(r[...,:1])
    for _ in range(10):
        scaled=r*beta
        free=scaled>floor
        volume=torch.maximum(scaled,floor).sum(-1,keepdim=True)
        slope=(r*free).sum(-1,keepdim=True).clamp_min(1e-12)
        beta=(beta-(volume-1)/slope).clamp(BOUND,1.)
    residual=(beta*r-floor).clamp_min(0)
    denom=residual.sum(-1,keepdim=True)
    gold=floor.gather(-1,y)+BOUND*residual.gather(-1,y)/denom
    assert torch.all((denom-BOUND).abs()<3e-6)
    return gold.squeeze(-1)


def alternative_targets(floor,r,y):
    fl=floor.gather(-1,y).squeeze(-1)
    hit=r.gather(-1,y).squeeze(-1)
    spare=(r-floor).clamp_min(0)
    return (fl+BOUND*hit,fl+BOUND*spare.gather(-1,y).squeeze(-1)/spare.sum(-1))


def declist(states):
    return {k:v.detach().cpu().tolist() for k,v in states.items()}


def weights_tensor(fit):
    return {k:torch.as_tensor(v,device="cuda") for k,v in fit.items()}


class Predictor(nn.Module):
    def __init__(self,dimension,out=48):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dimension,WIDTH),nn.SiLU(),nn.Linear(WIDTH,out))

    def forward(self,x):
        return self.net(x)


def with_model(x,fit):
    typ=fit["kind"]
    v=weights_tensor(fit["values"])
    if typ=="ridge":
        return x@v["weights"]+v["bias"]
    short=linear(x,v["net.0.weight"],v["net.0.bias"])
    return linear(torch.nn.functional.silu(short),v["net.2.weight"],v["net.2.bias"])


@torch.inference_mode()
def calibration(valid,dec,lift,design,standard,candidates,basis):
    x=(design-standard["mean"])/standard["std"]
    yy=valid[basis+"_target"]/standard["target_scale"]
    store=[]
    for name,params in candidates:
        delta=with_model(x,params)*standard["target_scale"]
        mse=float(((delta/standard["target_scale"]-yy).square()).mean())
        store.append(dict(name=name,delta=delta,teacher_mse=mse,
                          skill=1-mse/float(yy.square().mean())))
    nll=np.zeros((len(candidates),len(SCALES)),dtype=np.float64)
    base_drift=0.
    # Compute the costly common vocabulary baseline only once per batch.
    for idx in torch.arange(len(x),device="cuda").split(WRITE_BATCH):
        target=valid["y"][idx,None]
        lp=linear(valid["short"][idx],dec).log_softmax(-1)
        ref=lp.gather(-1,target).squeeze(-1)
        drift=float((ref-valid["local"][idx]).abs().max())
        assert drift<=1e-4
        base_drift=max(base_drift,drift)
        nll[:,0]-=float(ref.double().sum())
        floor=(1-BOUND)*lp.exp()
        for row,info in enumerate(store):
            adjustment=linear(info["delta"][idx],lift)
            for col,scale in enumerate(SCALES[1:],start=1):
                r=(lp+scale*adjustment).softmax(-1)
                hp=projected_target(floor,r,target)
                nll[row,col]-=float(hp.double().log().sum())
    for row,item in enumerate(store):
        item.update(nll=dict(zip(map(str,SCALES),(nll[row]/len(x)).tolist())),base_drift=base_drift)
        del item["delta"]
    return store


def fit_all(prior,root,seed,basis):
    train,valid=(load(root,k) for k in ("train","validation"))
    mod,_=load_model(prior)
    dec=mod.get_output_embeddings().weight.detach().float()
    del mod
    with np.load(root/"basis.npz",allow_pickle=False) as z:
        lift=dec@torch.as_tensor(z[basis],device="cuda")
    groups=np.unique(train["group"])
    rng=np.random.default_rng(seed)
    selected=rng.choice(groups,round(.75*len(groups)),replace=False)
    choices=np.flatnonzero(np.isin(train["group"],selected))
    idx=torch.as_tensor(rng.choice(choices,size=(AGES[-1],BATCH),replace=True),device="cuda")
    ordered=torch.as_tensor(rng.choice(choices,size=BUDGETS[-1],replace=True),device="cuda")
    teacher=train[basis+"_target"]
    t_scale=teacher[ordered].square().mean().sqrt().clamp_min(.01)
    target=teacher/t_scale
    result={}
    for arm in ARMS:
        x=x_fields(train,basis,arm)
        normal=x[ordered]
        mean=normal.mean(0)
        scale=normal.std(0,unbiased=False).clamp_min(.01)
        design=(x-mean)/scale
        standard=dict(mean=mean,std=scale,target_scale=t_scale)
        models=[]
        nonlinear={}
        ridge={}
        torch.manual_seed(seed)
        model=Predictor(x.shape[1]).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        for age in range(AGES[-1]+1):
            if age in AGES:
                nonlinear[str(age)]=dict(kind="nonlinear",values=declist(model.state_dict()))
            if age==AGES[-1]:
                break
            draw=idx[age]
            obj=(model(design[draw])-target[draw]).square().mean()
            opt.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        for budget in BUDGETS:
            draw=ordered[:budget]
            a=design[draw].double()
            b=target[draw].double()
            am,bm=a.mean(0),b.mean(0)
            a,b=a-am,b-bm
            unc=a.T@a
            penalty=.01*budget*torch.eye(a.shape[1],device=a.device,dtype=a.dtype)
            coef=torch.linalg.solve(unc+penalty,a.T@b)
            ridge[str(budget)]=dict(kind="ridge",values=declist(
                dict(weights=coef.float(),bias=(bm-am@coef).float())))
        for family in (nonlinear,ridge):
            models.extend(family.items())
        outcomes=calibration(valid,dec,lift,x_fields(valid,basis,arm),standard,models,basis)
        register={}
        for family in (nonlinear,ridge):
            eligible=[(row["nll"][str(s)],i,s) for i,row in enumerate(outcomes)
                      if row["name"] in family for s in SCALES]
            value,i,s=min(eligible)
            key=outcomes[i]["name"]
            typ=family[key]["kind"]
            register[typ]=dict(name=key,scale=s,loss=value,fit=family[key])
        result[arm]=dict(standard=declist(standard),traces=outcomes,selected=register)
    path=root/"fits"
    path.mkdir(exist_ok=True)
    write(path/f"{basis}-{seed}.json",dict(seed=seed,basis=basis,train_hosts=len(selected),
        train=sha_file(root/"features"/"train.json"),validation=sha_file(root/"features"/"validation.json"),
        protocol=sha_file(root/"PROTOCOL.md"),basis_receipt=sha_file(root/"basis.json"),arms=result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("prior",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("basis",choices=BASES)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    fit_all(a.prior,a.root,a.seed,a.basis)
