"""Mass-matched lexical and pretrained causal-source probability readers."""
import json

import numpy as np

from prepare import sha_file

BUDGET=.15
BOUND=-np.expm1(-BUDGET)
MASSES=(0.,.0125,.025,.05,.075,.10,.125,float(BOUND))
SEEDS=(220517,220531,220549)
ARMS=("query","source")
RIDGE=.005


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")


def load(root,role):
    stamp=root/"features"/f"{role}.json"
    data=root/"features"/f"{role}.npz"
    assert sha_file(data)==read(stamp)["sha256"]
    with np.load(data,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def features(d,mode):
    value=np.maximum(d["query"],-36.)/10
    depth=d["depth"]/8
    age=np.log2(np.maximum(d["age"],8))/10
    if mode=="source":
        source=np.maximum(d["source"],-36.)/10
        extra=(source,source-value)
    else:
        extra=(value**2,value*depth)
    return np.stack((depth,age,d["dup"],value,*extra),axis=-1).astype(np.float64)


def start(d):
    score=.70*d["depth"]-.35*np.log2(np.maximum(d["age"],8))
    return score.astype(np.float64)


def weights(d,raw):
    v=d["valid"]
    safe=np.where(v,raw,-1e9)
    u=np.exp(safe-safe.max(1,keepdims=True))*v
    return u/np.maximum(u.sum(1,keepdims=True),1e-300)


def prob(d,w,alpha):
    active=d["valid"].any(1)
    local=np.exp(d["local"].astype(np.float64))
    proposed=(1-alpha*active)*local+alpha*(w*d["gold"]).sum(1)
    assert np.all(proposed>=local*np.exp(-BUDGET)-1e-14)
    return proposed


def objective(theta,d,x,alpha):
    w=weights(d,start(d)+x@theta)
    share=(w*d["gold"]).sum(1)
    p=prob(d,w,alpha)
    slope=(alpha/p)[:,None]*w*(share[:,None]-d["gold"])
    nll=-np.log(p).mean()+.5*RIDGE*np.dot(theta,theta)
    gradient=np.einsum("ij,ijk->k",slope,x)/len(w)+RIDGE*theta
    return nll,gradient


def intervene(d,w,alpha):
    v=d["value"]
    correct=d["gold"]&d["valid"]
    wrong=~correct&d["valid"]
    at=wrong.argmax(1)
    recipient=v[np.arange(len(v)),at]
    sham_donor=wrong&(v!=recipient[:,None])
    a=(w*correct).sum(1)
    b=(w*sham_donor).sum(1)
    dose=np.minimum(a,b)
    paired=dose>0
    received=v==recipient[:,None]
    recipient_mask=received&(np.arange(v.shape[1])[None,:]==at[:,None])
    oracle=prob(d,w,alpha)
    def transport(src,total,restore=False):
        moved=w*src*(dose/np.maximum(total,1e-300))[:,None]
        returned=moved if restore else dose[:,None]*recipient_mask
        modified=w-moved+returned
        np.testing.assert_allclose(modified.sum(1),w.sum(1),rtol=0,atol=2e-14)
        return np.log(oracle)-np.log(prob(d,modified,alpha))
    raw=transport(correct,a)
    sham=transport(sham_donor,b)
    restored=transport(correct,a,True)
    assert np.max(np.abs(sham),initial=0)<5e-12 and np.max(np.abs(restored),initial=0)<5e-12
    return paired,raw,sham,restored
