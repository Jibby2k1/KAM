"""Fit signed membership probabilities independently of a frozen conditional read."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from native_tape import sha,write

SEEDS=(942661,942673,942707)
SCALES=(0.,.25,.5,.75,1.,1.25,1.5)
CAPS=(0.,.05,.15,.40,None)
MODES=("intercept","affine","product","isotonic")
EPS=1e-12
RIDGE=.00015


def read(path):
    return json.loads(path.read_text())


def sigmoid(a):
    return 1/(1+np.exp(-np.clip(a,-40,40)))


def logit(a):
    a=np.clip(a,EPS,1-EPS)
    return np.log(a)-np.log1p(-a)


def load(features,receipt_file,role):
    receipt=read(receipt_file)
    path=features/f"{role}.npz"
    assert sha(path)==receipt["roles"][role]["sha256"]
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def take(data,index):
    return {k:v[index] for k,v in data.items()}


def enrolled(data,repeat):
    rng=np.random.default_rng(repeat)
    sources=np.unique(data["docs"])
    assert len(sources)==40
    chosen=np.sort(rng.choice(sources,32,replace=False))
    ids=np.isin(data["docs"],chosen)
    return take(data,ids),hashlib.sha256(chosen.astype("<i4").tobytes()).hexdigest()


def offsets(data):
    return logit(data["support"]),data["gold"].any(1).astype(float)


def loss_from_logit(z,y):
    return np.logaddexp(0,z)-y*z


def newton(data,mode):
    dims={"intercept":1,"affine":6,"product":8}[mode]
    use=data["active"]
    x=data["gate"][use,:dims].astype(float)
    b,y=offsets(data)
    b,y=b[use],y[use]
    w=np.zeros(dims)
    regularizer=np.full(dims,RIDGE)
    regularizer[0]=0.
    history=[]
    for step in range(41):
        z=b+x@w
        p=sigmoid(z)
        risk=float(loss_from_logit(z,y).mean()+.5*np.dot(w*w,regularizer))
        history.append(risk)
        grad=(x.T@(p-y))/len(x)+regularizer*w
        if np.abs(grad).max()<1e-8 or step==40:
            break
        h=x.T@(x*(p*(1-p))[:,None])/len(x)+np.diag(regularizer+1e-10)
        v=np.linalg.solve(h,grad)
        for exponent in range(22):
            trial=w-v*(.5**exponent)
            tr=float(loss_from_logit(b+x@trial,y).mean()+.5*np.dot(trial*trial,regularizer))
            if tr<=risk:
                w=trial
                break
        else:
            raise RuntimeError("Newton search failed before convergence")
    return dict(weights=w.tolist(),history=history)


def isotonic(data):
    use=data["active"]
    p=data["support"][use]
    y=data["gold"][use].any(1)
    order=np.argsort(p,kind="stable")
    x,starts,sizes=np.unique(p[order],return_index=True,return_counts=True)
    counts=np.add.reduceat(y[order].astype(float),starts)
    blocks=[]
    for a,n,v in zip(x,sizes,counts,strict=True):
        blocks.append((float(a),int(n),float(v)))
        while len(blocks)>=2 and blocks[-2][2]*blocks[-1][1]>blocks[-1][2]*blocks[-2][1]:
            right,n2,v2=blocks.pop()
            _,n1,v1=blocks.pop()
            blocks.append((right,n1+n2,v1+v2))
    return dict(right=[b[0] for b in blocks],values=[float(np.clip(b[2]/b[1],1e-5,1-1e-5)) for b in blocks])


def delta(data,model,mode):
    if mode=="isotonic":
        x=np.asarray(model["right"])
        j=np.minimum(np.searchsorted(x,data["support"]),len(x)-1)
        return logit(np.asarray(model["values"])[j])-logit(data["support"])
    w=np.asarray(model["weights"])
    return data["gate"][:,:len(w)]@w


def cap_membership(base,new,budget):
    if budget is None:
        return new
    maximum=-np.expm1(np.log1p(-base)-budget)
    return np.minimum(new,maximum)


def policy(data,model,mode,scale,budget):
    b=data["support"]
    q=sigmoid(logit(b)+scale*delta(data,model,mode))
    return np.where(data["active"],cap_membership(b,q,budget),0.)


def event_prob(b,hit):
    return np.where(hit,b,1-b)


def choose(data,model,mode,budget):
    hit=data["gold"].any(1)
    risks=[float(-np.log(event_prob(policy(data,model,mode,s,budget),hit)).mean()) for s in SCALES]
    at=int(np.argmin(risks))
    return dict(scale=SCALES[at],validation=risks)


def key(budget):
    return "uncapped" if budget is None else f"{budget:.2f}"


def fit(parent,out,seed):
    previous=parent/"features"
    receipt=previous/"fit-features.json"
    prior_seal=parent/"run"/"SEAL.json"
    assert read(prior_seal)["fit_features"]==sha(receipt)
    data=load(previous,receipt,"fit")
    cal=load(previous,receipt,"cal")
    assert set(data["docs"]).isdisjoint(cal["docs"])
    train,split=enrolled(data,seed)
    models={}
    for mode in MODES:
        model=isotonic(train) if mode=="isotonic" else newton(train,mode)
        models[mode]=dict(model=model,scales={key(b):choose(cal,model,mode,b) for b in CAPS})
    write(out/f"fit-{seed}.json",dict(seed=seed,prior_seal=sha(prior_seal),fit_source=sha(receipt),
                                      training_articles=32,training_targets=len(train["p"]),split=split,models=models))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    a.out.mkdir(mode=0o700,exist_ok=True)
    fit(a.prior,a.out,a.seed)
