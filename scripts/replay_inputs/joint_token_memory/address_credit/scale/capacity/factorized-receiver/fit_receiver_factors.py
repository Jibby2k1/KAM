"""Fit two convex calibration heads on archived train hosts and select on validation."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn import functional as F

from fit_address import SEEDS, read, sha, write

PENALTIES = (1e-4,1e-3,1e-2,.1)
EPS = 1e-9


def load(root, role, seed):
    dest=root/f"{role}.npz"
    stamp=read(root/f"{role}.json")
    assert stamp["role"]==role and sha(dest)==stamp["sha256"]
    with np.load(dest,allow_pickle=False) as a:
        groups=set(a["groups"].tolist())
        assert len(groups)==stamp["groups"]
        stem=f"{seed}_"
        x={k[len(stem):]:torch.from_numpy(a[k].reshape(-1,*a[k].shape[2:]))
           for k in a.files if k.startswith(stem)}
    assert len(x["member"])==stamp["targets"]
    return x,groups,stamp


def normalize(a, center, scale):
    return (a.double()-center)/scale


def scaling(a):
    x=a.double()
    return x.mean(0),x.std(0,unbiased=False).clamp_min(.02)


def design(x):
    raw=x["features"].double()
    y=x["per_token"].double()
    cross=y*raw[:,None,[2,4,5,6]]
    candidate=torch.cat((y,cross),-1)
    mass=torch.cat((torch.ones_like(raw[:,:1]),raw),-1)
    return (mass,candidate)


def prepare(x, scales=None):
    raw,y=design(x)
    if scales is None:
        center,scale=scaling(raw[:,1:])
        wc,ws=scaling(y[x["active"]])
        scales=(center,scale,wc,ws)
    center,scale,wc,ws=scales
    member=x["member"]
    active=x["active"]
    global_mass=x["support_mass"].double().clamp(EPS,1-EPS)
    q=x["global_cond"].double()
    assert torch.all(active.any(-1)) and torch.all(x["winner"].sum(-1)==member.long())
    mass_x=torch.cat((raw[:,:1],normalize(raw[:,1:],center,scale)),-1)
    cond_x=normalize(y,wc,ws)
    right=x["winner"].float().argmax(-1)
    logq=q.clamp_min(EPS).log().masked_fill(~active,-torch.inf)
    return dict(mass=(mass_x,global_mass.logit(),member.double()),
                cond=(cond_x[member],logq[member],right[member]),scales=scales)


def logistic(z,inputs):
    x,bias,selected=inputs
    return F.binary_cross_entropy_with_logits(bias+x@z,selected)


def conditional(z,inputs):
    x,base,truth=inputs
    return F.cross_entropy(base+x@z,truth)


def optimize(loss,train,dev):
    options=[]
    zero=torch.zeros(8,dtype=torch.float64)
    initial=float(loss(zero,dev))
    for penalty in PENALTIES:
        def score(number):
            beta=torch.tensor(number,dtype=torch.float64,requires_grad=True)
            objective=loss(beta,train)+penalty*beta.square().sum()/2
            grad,=torch.autograd.grad(objective,(beta,))
            return float(objective.detach()),grad.numpy()
        result=minimize(score,zero.numpy(),method="L-BFGS-B",jac=True,options={"maxiter":90,"ftol":1e-10})
        assert result.success and np.isfinite(result.x).all(), result.message
        weight=torch.as_tensor(result.x)
        options.append(dict(penalty=penalty, dev=float(loss(weight,dev)), fit=float(loss(weight,train)),
                            weight=result.x.tolist(), iterations=int(result.nit)))
    best=min(options,key=lambda row:(row["dev"],-row["penalty"]))
    return dict(initial=initial,chosen=best,records=options)


def fit(root, seed):
    factors=root/"receiver_factors"
    a,train_groups,train=load(factors,"train",seed)
    b,dev_groups,dev=load(factors,"validation",seed)
    assert train_groups.isdisjoint(dev_groups)
    for k in ("seal","rates","code"):
        assert train[k]==dev[k]
    assert train["seal"]==sha(root/"FIT_SEAL.json") and train["rates"]==sha(root/"SUPPORT_RATES.json")
    train_x=prepare(a)
    dev_x=prepare(b,train_x["scales"])
    membership=optimize(logistic,train_x["mass"],dev_x["mass"])
    ranking=optimize(conditional,train_x["cond"],dev_x["cond"])
    groups=dict(train=len(train_groups),validation=len(dev_groups))
    n=dict(train=len(a["member"]),validation=len(b["member"]))
    positive=dict(train=int(a["member"].sum()),validation=int(b["member"].sum()))
    frac=positive["validation"]/n["validation"]
    support_delta=membership["initial"]-membership["chosen"]["dev"]
    cond_delta=ranking["initial"]-ranking["chosen"]["dev"]
    output=root/"receiver_calibration"
    output.mkdir(exist_ok=True)
    dest=output/f"{seed}.json"
    assert not dest.exists()
    write(dest,dict(seed=seed,groups=groups,targets=n,hits=positive,scales=[x.tolist() for x in train_x["scales"]],
                   membership=membership,conditional=ranking,
                   validation_ordinary_gain=dict(membership=support_delta,
                                                  conditional=frac*cond_delta,
                                                  combined=support_delta+frac*cond_delta),
                   train=sha(factors/"train.json"),validation=sha(factors/"validation.json"),
                   seal=train["seal"],rates=train["rates"],features=train["code"],
                   protocol=sha(root/"FACTOR_PROTOCOL.md"),code=sha(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(a.root,a.seed)
