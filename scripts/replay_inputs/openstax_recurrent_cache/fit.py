"""Fit matched OpenStax count, neural, and causal memory comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

import prior_counts as counts
import prior_native as prior

prior.AGES=(0,64,192,384)
WIDTH=128
N=384*32
GATE_CAP=.75
HELD=("test_government","test_history")


def get(root,name):
    with np.load(root/f"{name}.npz") as data:
        return dict(data)


def train_rows(data,seed):
    order=np.random.default_rng(seed+791).permutation(len(data))[:N]
    if len(order)!=N:
        raise ValueError("insufficient fixed ordinary byte exposures")
    return data[order]


def array_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def count_levels(training,test):
    y=training[:,1:].ravel()
    target=test[:,1:].ravel()
    prior_counts=np.bincount(y,minlength=256)
    p=np.repeat(((prior_counts[target]+.5)/(prior_counts.sum()+128))[:,None],
                len(counts.STRENGTHS),axis=1)
    for order in range(1,6):
        a=counts.contexts(training,order)
        b=counts.contexts(test,order)
        at=np.tile(np.arange(WIDTH)+1>=order,len(training))
        bt=np.tile(np.arange(WIDTH)+1>=order,len(test))
        sites,count=np.unique(a[at],return_counts=True)
        bytes_,byte_count=np.unique(a[at]*256+y[at],return_counts=True)
        n=counts.frequency(sites,count,b)[:,None]
        specific=counts.frequency(bytes_,byte_count,b*256+target)[:,None]
        p[bt]=((specific+p*counts.STRENGTHS)/(n+counts.STRENGTHS))[bt]
        yield order,np.log(p)


def select_counts(training,dev):
    best=(float("inf"),0,0,None)
    for order,logp in count_levels(training,dev):
        dev_nll=-logp.mean(axis=0)
        chosen=int(dev_nll.argmin())
        update=(float(dev_nll[chosen]),order,chosen)
        if update<best[:3]:
            best=(*update,logp[:,chosen].copy())
    return best


def held_counts(training,windows,order,idx):
    for depth,logp in count_levels(training,windows):
        if order==depth:
            return logp[:,idx].copy()
    raise ValueError("invalid backoff depth")


def cache_view(data,limit,sham=False):
    a={k:data[f"{limit}_{k}"] for k in ("values","length","lag")}
    a["windows"]=data["windows"]
    a["present"]=a["length"]>0
    if sham:
        v=a["values"].copy()
        far=a["lag"]>128
        for row in np.flatnonzero(far.sum(axis=1)>1):
            indices=np.flatnonzero(far[row])
            v[row,indices]=np.roll(v[row,indices],1+row%(len(indices)-1))
        a["values"]=v
    return a


def mixture(base,mem,gate,available):
    g=gate*available
    return -np.log((1-g)*base+g*mem)


def cache_probs(tape,params):
    features,available=prior.feature_tape(tape,"blind")
    y=tape["windows"][:,1:].ravel()
    mem,mass=prior.cache_probability(params[:3],features,available,tape["values"]==y[:,None])
    return mem,mass,available.any(axis=1)


def trace(base,mem,available):
    gain=np.log((.75*base+.25*np.where(available,mem,base))/base)
    z=gain.reshape(-1,WIDTH)
    state=np.zeros_like(z)
    for i in range(1,WIDTH):
        state[:,i]=.9*state[:,i-1]+.1*z[:,i-1]
    return state.ravel()


def features(tape,base,mem,mass,available,recur,reset=False):
    length=tape["length"].max(axis=1)/6
    size=tape["present"].sum(axis=1)/tape["present"].shape[1]
    if recur:
        last=trace(base,mem,available) if not reset else np.zeros_like(base)
    else:
        agreement=np.zeros_like(base)
        proposed=tape["values"]
        for i in range(proposed.shape[1]):
            agreement+=mass[:,i]*(mass*(proposed[:,i,None]==proposed)).sum(axis=1)
        last=agreement
    return np.column_stack([np.ones(len(base)),length,size,last])


def fit_gate(tape,base,mem,mass,available,recur):
    x=features(tape,base,mem,mass,available,recur)[available]
    b=base[available]
    m=mem[available]
    def objective(theta):
        prediction=expit(x@theta)
        p=b+GATE_CAP*prediction*(m-b)
        slope=(GATE_CAP*(b-m)/p)*prediction*(1-p)
        return (-np.log(p).mean()+1e-4*(theta@theta),
                x.T@slope/len(b)+2e-4*theta)
    run=minimize(objective,np.zeros(4),jac=True,method="L-BFGS-B",
                 bounds=[(-8,8)]*4,options={"ftol":1e-11,"maxiter":75})
    return {"coefficients":run.x.tolist(),"converged":bool(run.success),"iterations":int(run.nit)}


def fit(root,seed,device):
    data=get(root,"train");dev=get(root,"dev")
    rows=train_rows(data["windows"],seed)
    output=root/f"seed-{seed}"
    output.mkdir(exist_ok=False)
    _,history=prior.train(data["windows"],seed,output,device,dev["windows"])
    net=prior.model_for(seed,device)
    checkpoint=output/"384.pt"
    net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    decoder=prior.logprobs(net,dev["windows"],device)
    cnll,order,alpha_idx,count=select_counts(rows,dev["windows"])
    long=cache_view(dev,4096)
    short=cache_view(dev,128)
    fits={
        "decoder_long":prior.fit_cache(decoder,long,"blind"),
        "count_short":prior.fit_cache(count,short,"blind"),
        "count_long":prior.fit_cache(count,long,"blind"),
    }
    mem,mass,available=cache_probs(long,fits["count_long"]["parameters"])
    for arm in ("stateless","recurrent"):
        fits[arm]=fit_gate(long,np.exp(count),mem,mass,available,arm=="recurrent")
    seal={"seed":seed,"source_hashes":{k:prior.stamp(root/f"{k}.npz") for k in ("train","dev")},
          "train_sample":array_hash(rows),"targets":int(len(rows)*WIDTH),
          "checkpoint_hash":prior.stamp(checkpoint),"history":history,"fits":fits,
          "count":{"dev_nll":cnll,"order":order,"alpha_idx":alpha_idx,
                   "alpha":float(counts.STRENGTHS[alpha_idx])}}
    prior.write(output/"seal.json",seal)


def summarize(data,losses):
    ids=np.repeat(data["chapter"],WIDTH)
    names,which=np.unique(ids,return_inverse=True)
    far=data["4096_lag"]>128
    values=data["4096_values"]
    lexical=np.zeros(len(ids),bool)
    for k in range(values.shape[1]):
        lexical|=far[:,k]&np.any(far&(values[:,k,None]!=values),axis=1)
    out={}
    for group,include in (("all",np.ones(len(ids),bool)),("different_far_values",lexical)):
        n=np.bincount(which[include],minlength=len(names))
        out[group]={"chapter_counts":n.tolist(),
                    "sums":{arm:np.bincount(which[include],weights=nll[include],minlength=len(names)).tolist()
                            for arm,nll in losses.items()}}
    return out


def evaluate(root,seed,device):
    output=root/f"seed-{seed}"
    seal=json.loads((output/"seal.json").read_text())
    for role,digest in seal["source_hashes"].items():
        if prior.stamp(root/f"{role}.npz")!=digest:
            raise ValueError("invalid fit inputs")
    checkpoint=output/"384.pt"
    if prior.stamp(checkpoint)!=seal["checkpoint_hash"]:
        raise ValueError("invalid decoder checkpoint")
    train=train_rows(get(root,"train")["windows"],seed)
    if array_hash(train)!=seal["train_sample"]:
        raise ValueError("train exposures changed")
    net=prior.model_for(seed,device)
    net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    report={"seed":seed,"domains":{},"seal_hash":prior.stamp(output/"seal.json")}
    for domain in HELD:
        data=get(root,domain)
        long=cache_view(data,4096)
        base=np.exp(held_counts(train,data["windows"],seal["count"]["order"],seal["count"]["alpha_idx"]))
        decoder=np.exp(prior.logprobs(net,data["windows"],device).astype(float))
        nll={"count":-np.log(base),"decoder":-np.log(decoder)}
        pairs=(("count_long",long,base),("count_short",cache_view(data,128),base),
               ("decoder_long",long,decoder),("far_sham",cache_view(data,4096,True),base))
        for arm,tape,prob in pairs:
            params=seal["fits"]["count_long" if arm=="far_sham" else arm]["parameters"]
            m,_,ok=cache_probs(tape,params)
            nll[arm]=mixture(prob,m,params[-1],ok)
        m,mass,ok=cache_probs(long,seal["fits"]["count_long"]["parameters"])
        for arm in ("stateless","recurrent","reset"):
            key="recurrent" if arm=="reset" else arm
            x=features(long,base,m,mass,ok,key=="recurrent",arm=="reset")
            theta=seal["fits"][key]["coefficients"]
            nll[arm]=mixture(base,m,GATE_CAP*expit(x@theta),ok)
        report["domains"][domain]={"test_hash":prior.stamp(root/f"{domain}.npz"),
                                   "tallies":summarize(data,nll)}
    prior.write(output/"held.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","held"));p.add_argument("root",type=Path)
    p.add_argument("seed",type=int);p.add_argument("--device",default="cuda");a=p.parse_args()
    (fit if a.phase=="fit" else evaluate)(a.root,a.seed,torch.device(a.device))
