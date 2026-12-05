"""Fit frozen causal byte decoders and evaluate equally sized prefix cache rules."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder

WIDTH, BATCH=128,32
AGES=(0,64,256,512)
CFG=TransformerConfig(d_model=32,n_heads=4,n_layers=2,d_ff=64,vocab_size=256,
                      max_seq_len=WIDTH,positional_encoding="sinusoidal")
LABELS=("base","blind","dated","dated_sham","dated_removed")


def stamp(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,value):
    with path.open("x") as f:
        f.write(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def model_for(seed,device):
    torch.manual_seed(seed)
    return ModernDecoder(CFG).to(device)


def logprobs(model, windows, device):
    result=[]
    model.eval()
    with torch.inference_mode():
        for i in range(0,len(windows),BATCH*4):
            block=torch.from_numpy(windows[i:i+BATCH*4].astype(np.int64)).to(device)
            scores=model(block[:,:WIDTH]).float()
            result.append(F.log_softmax(scores,dim=-1).gather(-1,block[:,1:,None]).cpu().numpy().ravel())
    return np.concatenate(result)


def train(rows,seed,folder,device,dev_rows):
    model=model_for(seed,device)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=device.type=="cuda")
    order=np.random.default_rng(seed+791).permutation(len(rows))[:AGES[-1]*BATCH]
    tape=torch.from_numpy(rows[order].astype(np.int64)).to(device)
    history={}
    running=[]
    for step in range(AGES[-1]+1):
        if step in AGES:
            path=folder/f"{step}.pt"
            torch.save(model.state_dict(),path)
            history[str(step)]={"weight_sha256":stamp(path),
                                "mean_train_loss_from_previous_checkpoint":float(np.mean(running)) if running else None,
                                "dev_plain_nll":float(-logprobs(model,dev_rows,device).mean())}
            running.clear()
        if step==AGES[-1]:
            break
        model.train()
        block=tape[step*BATCH:(step+1)*BATCH]
        optim.zero_grad(set_to_none=True)
        prediction=model(block[:,:WIDTH])
        loss=F.cross_entropy(prediction.reshape(-1,256).float(),block[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        running.append(float(loss.detach()))
    return model,history


def feature_tape(tape,arm):
    present=tape["present"]
    lexical=(tape["length"].astype(float)-2)/4
    age=np.log1p(tape["lag"].astype(float))/np.log(4097)
    if arm=="blind":
        extra=lexical*(1-age)
    elif arm=="dated_sham":
        extra=tape["match"].copy()
        known=tape["known"]
        for i in np.flatnonzero(tape["active"]):
            indices=np.flatnonzero(known[i])
            extra[i,indices]=np.roll(extra[i,indices],1+int(tape["query_year"][i])%(len(indices)-1))
    else:
        extra=tape["match"] if arm=="dated" else np.zeros_like(lexical)
    return np.stack([lexical,-age,extra],axis=-1),present


def cache_probability(coefficients, features, present, correct):
    score=np.einsum("rkd,d->rk",features,coefficients,optimize=False)
    score=np.where(present,score,-1e4)
    w=np.exp(score-score.max(axis=1,keepdims=True))*present
    mass=w/np.maximum(1,w.sum(axis=1,keepdims=True))
    return (mass*correct).sum(axis=1),mass


def fit_cache(logp,tape,arm):
    feats,present=feature_tape(tape,arm)
    active=present.any(axis=1)
    x, mask=feats[active],present[active]
    correct=(tape["values"]==tape["windows"][:,1:].ravel()[:,None])[active]
    base=np.exp(logp[active].astype(np.float64))
    def objective(params):
        mem,mass=cache_probability(params[:3],x,mask,correct)
        gate=params[3]
        prob=(1-gate)*base+gate*mem
        change=mass*(correct-mem[:,None])
        dmem=np.einsum("rk,rkd->rd",change,x,optimize=False)
        gradient=np.r_[np.mean(-gate*dmem/prob[:,None],axis=0),np.mean((base-mem)/prob)]
        return -np.log(prob).mean(),gradient
    res=minimize(objective,[1,.5,.5,.20],jac=True,method="L-BFGS-B",
                 bounds=[(0,7),(0,7),(0,7),(0,.75)],options={"ftol":1e-11,"maxiter":75})
    return {"parameters":res.x.tolist(),"converged":bool(res.success),
            "iterations":int(res.nit),"dev_active_loss":float(res.fun)}


def losses(logp,tape,params,arm):
    x,allowed=feature_tape(tape,arm)
    expected=tape["windows"][:,1:].ravel()
    mem,mass=cache_probability(params[:3],x,allowed,tape["values"]==expected[:,None])
    gate=params[3]*allowed.any(axis=1)
    p=(1-gate)*np.exp(logp.astype(float))+gate*mem
    if np.min(p)<=0:
        raise ValueError("matched cache must keep a positive base probability")
    return -np.log(p), (mass*tape["match"]).sum(axis=1)


def fit_stage(root,seed,device):
    train_tape=np.load(root/"train-tape.npz")["windows"]
    dev=np.load(root/"dev-tape.npz")
    folder=root/f"seed-{seed}"
    folder.mkdir(exist_ok=False)
    net,history=train(train_tape,seed,folder,device,dev["windows"])
    dev_logp=logprobs(net,dev["windows"],device)
    fit={"arm":{arm:fit_cache(dev_logp,dev,arm) for arm in ("blind","dated")},
         "seed":seed,"checkpoints":history,"parameters":sum(p.numel() for p in net.parameters()),
         "train_hash":stamp(root/"train-tape.npz"),"dev_hash":stamp(root/"dev-tape.npz"),
         "exposures":BATCH*WIDTH*AGES[-1],"device":str(device)}
    write(folder/"seal.json",fit)


def held_stage(root,seed,device):
    folder=root/f"seed-{seed}"
    seal_path=folder/"seal.json"
    fit=json.loads(seal_path.read_text())
    for split in ("train","dev"):
        if stamp(root/f"{split}-tape.npz")!=fit[f"{split}_hash"]:
            raise ValueError("changed fitted input")
    ckpath=folder/f"{AGES[-1]}.pt"
    if stamp(ckpath)!=fit["checkpoints"][str(AGES[-1])]["weight_sha256"]:
        raise ValueError("unexpected trained weights")
    model=model_for(seed,device)
    model.load_state_dict(torch.load(ckpath,weights_only=True,map_location="cpu"))
    tape=np.load(root/"test-tape.npz")
    logp=logprobs(model,tape["windows"],device)
    runs={"base":-logp.astype(float)}
    matched={}
    for arm in LABELS[1:]:
        owner="blind" if arm=="blind" else "dated"
        score,mass=losses(logp,tape,fit["arm"][owner]["parameters"],arm)
        runs[arm]=score
        matched[arm]=mass
    index=np.repeat(tape["article"],WIDTH)
    unique,ids=np.unique(index,return_inverse=True)
    result={"seed":seed,"test_hash":stamp(root/"test-tape.npz"),"seal_hash":stamp(seal_path),
            "fits":fit["arm"],"checkpoints":fit["checkpoints"],"parameters":fit["parameters"],
            "pooled":{}}
    selectors={"all":np.ones(len(ids),bool),"active_date":tape["active"],"conflicting_date":tape["conflict"]}
    for name,selected in selectors.items():
        source=np.bincount(ids[selected],minlength=len(unique))
        result["pooled"][name]={"article_counts":source.tolist(),
            "nll_sums":{arm:np.bincount(ids[selected],weights=runs[arm][selected],minlength=len(unique)).tolist()
                        for arm in LABELS},
            "matching_date_mass":{arm:float(matched[arm][selected].mean()) if np.any(selected) else None
                                   for arm in matched}}
    write(folder/"held.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","held"))
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    fn=fit_stage if a.phase=="fit" else held_stage
    fn(a.root,a.seed,torch.device(a.device))
