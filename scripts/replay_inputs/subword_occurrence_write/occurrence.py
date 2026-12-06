"""Fixed experts, causal clause keys, and matched static/occurrence writes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
import torch
from torch import nn
from torch.nn import functional as F

from prepare import DIM, K, TARGETS, VOCAB, prefix_sketch, sha, write

SEEDS=(881431,881449,881461)
DOMAINS=("darwin","dickens","doyle")
ARMS=("static","occurrence")
LOCK="932a15c0b6de2dd6f9a25dc0b580587b9d5f0936899d59733e59fa81d16143a5"
CONTROLS={"clause_over_lexical":("lexical","clause"),"lexical_over_counts":("counts","lexical"),
          "occurrence_over_static":("static","occurrence"),"occurrence_over_clause":("clause","occurrence"),
          "outer_alignment":("occurrence_sham","occurrence")}


def load(root,name):
    with np.load(root/f"{name}.npz") as data:
        return dict(data)


class Counts:
    def __init__(self,source):
        docs=np.split(source["ids"],source["ends"][:-1])
        raw=np.bincount(source["ids"],minlength=VOCAB)+.1
        self.mass=raw/raw.sum()
        self.conditional=[Counter() for _ in range(4)]
        self.total=[Counter() for _ in range(4)]
        prototype=np.zeros((VOCAB,DIM),np.float64)
        counts=np.zeros(VOCAB,np.int64)
        for d in docs:
            for i in range(1,len(d)):
                y=int(d[i])
                for size in range(1,min(4,i)+1):
                    key=tuple(map(int,d[i-size:i]))
                    self.conditional[size-1][(*key,y)]+=1
                    self.total[size-1][key]+=1
                prototype[y]+=prefix_sketch(d,i,source["delimiters"])
                counts[y]+=1
        self.prototype=(prototype/np.maximum(counts[:,None],1)).astype(np.float32)

    def observed(self,windows):
        view=windows[:,65:].ravel()
        p=self.mass[view].copy()
        for n,a in enumerate((24.,24.,16.,12.),start=1):
            prev=np.stack([windows[:,65-n+j:129-n+j].ravel() for j in range(n)],axis=1)
            m=len(prev)
            cx=self.conditional[n-1]
            tx=self.total[n-1]
            denom=np.fromiter((tx.get(tuple(row),0) for row in prev),np.float64,count=m)
            numer=np.fromiter((cx.get((*row,y),0) for row,y in zip(prev,view)),np.float64,count=m)
            p=(numer+a*p)/(denom+a)
        return p


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def frame(data,counts):
    w=data["windows"]
    y=w[:,65:].ravel()
    depth=data["depth"]
    p=depth>0
    age=data["age"]
    value=data["value"]
    right=(value==y[:,None])&p
    q=normalize(data["query"].astype(np.float32))
    key=normalize(data["key"].astype(np.float32))
    static=normalize(counts.prototype[value])
    ctx=(q[:,None]*key).sum(axis=-1)
    fs=np.stack((depth/4,-np.log1p(age.astype(np.float64))/np.log(2049),ctx),axis=-1)
    maximum=depth.max(axis=-1,keepdims=True)
    far_best=(right&(age>128)&(depth==maximum)).any(axis=-1)
    foil=(p&~right&(depth==maximum)).any(axis=-1)
    group=np.repeat(data["groups"],TARGETS)
    return {"x":fs,"p":p,"y":right,"b":counts.observed(w),"q":q,"k":key,"prototype":static,"age":age,"group":group,
            "target":y,"depth":depth,"ambiguity":far_best&foil}


def weights(scores,present):
    masked=np.where(present,scores,-1e4)
    e=np.exp(masked-masked.max(axis=-1,keepdims=True))*present
    return e/np.maximum(e.sum(axis=-1,keepdims=True),1)


def predict(base,cache,present,g):
    u=g*present.any(axis=-1)
    return (1-u)*base+u*cache


def dev_fit(f):
    present,correct=f["p"],f["y"]
    b=f["b"]
    usable=present.any(axis=-1)
    def obj(theta,n,held_g):
        gamma=theta[n] if held_g is None else held_g
        x=f["x"][...,:n]
        W=weights(x@theta[:n],present)
        c=(W*correct).sum(axis=-1)
        P=predict(b,c,present,gamma)
        local=-gamma*usable/P
        da=x.reshape(-1,n).T@(W*(correct-c[:,None])*local[:,None]).ravel()/len(b)
        if held_g is None:
            da=np.r_[da,np.mean(usable*(b-c)/P)]
        return -np.log(P).mean()+.0001*(theta@theta),da+.0002*theta
    a=minimize(obj,[2.,.5,1.,.15],args=(3,None),method="L-BFGS-B",jac=True,
               bounds=[(0,14),(0,14),(0,14),(0,.8)],options={"ftol":1e-12,"maxiter":150})
    if not a.success:
        raise ValueError("failed clause calibration")
    c=minimize(obj,[2.,.5],args=(2,a.x[3]),method="L-BFGS-B",jac=True,
               bounds=[(0,14),(0,14)],options={"ftol":1e-12,"maxiter":150})
    if not c.success:
        raise ValueError("failed lexical calibration")
    return {"clause":a.x[:3].tolist(),"lexical":c.x.tolist(),"gamma":float(a.x[3]),
            "clause_train_obj":float(a.fun),"lexical_train_obj":float(c.fun)}


class Write(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Linear(DIM,12,bias=False)
        self.gain=nn.Parameter(torch.zeros(()))

    def embed(self,x):
        return F.normalize(self.shared(x),dim=-1,eps=1e-6)

    def forward(self,q,k):
        return (self.embed(q)[:,None]*self.embed(k)).sum(dim=-1)*4*self.gain.tanh()


def read(model,f,o,idx,key):
    q=torch.from_numpy(f["q"][idx])
    k=torch.from_numpy(key[idx])
    p=torch.from_numpy(f["p"][idx])
    right=torch.from_numpy(f["y"][idx])
    logits=torch.from_numpy(o[idx])+model(q,k)
    z=torch.where(p,logits,-torch.inf)
    z=torch.where(p.any(dim=-1,keepdim=True),z,0)
    probabilities=z.softmax(dim=-1)*p
    return (probabilities*right).sum(-1),p.any(dim=-1)


def losses(model,f,o,g,key):
    src=[]
    with torch.inference_mode():
        for i in range(0,len(o),1024):
            idx=slice(i,i+1024)
            c,ok=read(model,f,o,idx,key)
            z=(1-g*ok.to(c.dtype))*torch.from_numpy(f["b"][idx])+g*c
            src.append(-z.log().numpy())
    return np.concatenate(src)


def geometry(model,f):
    with torch.inference_mode():
        z=model.embed(torch.from_numpy(f["q"][::31])).numpy()
    v=np.linalg.svd(z-z.mean(axis=0),compute_uv=False).astype(np.float64)**2
    v=v/v.sum()
    return {"variance":v.tolist(),"effective_rank":float(np.exp(-np.sum(v[v>0]*np.log(v[v>0]))))}


def fit(root,seed):
    if sha(root/"PROTOCOL.md")!=LOCK:
        raise ValueError("protocol changed")
    r=json.loads((root/"source-receipt.json").read_text())
    if sha(root/"count-train.npz")!=r["count_sha256"] or any(sha(root/f"{n}.npz")!=r["sources"][n]["sha256"] for n in ("fit","dev")):
        raise ValueError("fit manifest changed")
    counts=Counts(load(root,"count-train"))
    dev=frame(load(root,"dev"),counts)
    train=frame(load(root,"fit"),counts)
    static=dev_fit(dev)
    td=train["x"]@static["clause"]
    dd=dev["x"]@static["clause"]
    g=static["gamma"]
    folder=root/f"seed-{seed}"
    folder.mkdir()
    out={"protocol":LOCK,"seed":seed,"training_targets_per_pass":len(td),
         "data_source_sha256":sha(root/"source-receipt.json"),"baseline":static,"arms":{}}
    start=-np.log(predict(dev["b"],(weights(dd,dev["p"])*dev["y"]).sum(-1),dev["p"],g)).mean()
    for arm in ARMS:
        torch.manual_seed(seed+641)
        model=Write()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.01)
        kname="prototype" if arm=="static" else "k"
        runs=[]
        best=np.inf
        for j in range(6):
            if j:
                order=np.random.default_rng(seed*3+j).permutation(len(td))
                for i in range(0,len(td),1024):
                    idx=order[i:i+1024]
                    c,ok=read(model,train,td,idx,train[kname])
                    z=(1-g*ok.to(c.dtype))*torch.from_numpy(train["b"][idx])+g*c
                    optimizer.zero_grad(set_to_none=True)
                    (-z.log().mean()).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                    optimizer.step()
            value=float(losses(model,dev,dd,g,dev[kname]).mean())
            if not j and abs(value-start)>1e-12:
                raise ValueError("initial architecture does not match fixed cache")
            runs.append({"pass":j,"dev_loss":value,"geometry":geometry(model,dev)})
            if value<best:
                chosen=j
                best=value
                torch.save(model.state_dict(),folder/f"{arm}.pt")
        out["arms"][arm]={"selected_pass":chosen,"history":runs,"checkpoint":sha(folder/f"{arm}.pt"),
                          "parameters":sum(x.numel() for x in model.parameters())}
    write(root/f"fit-{seed}.json",out)


def seal(root):
    files={k:sha(root/k) for k in ("PROTOCOL.md","source-receipt.json")}
    for seed in SEEDS:
        filename=f"fit-{seed}.json"
        record=json.loads((root/filename).read_text())
        if record["protocol"]!=LOCK or record["data_source_sha256"]!=files["source-receipt.json"]:
            raise ValueError("mismatched fit protocol")
        files[filename]=sha(root/filename)
        for arm in ARMS:
            name=f"seed-{seed}/{arm}.pt"
            files[name]=sha(root/name)
            if files[name]!=record["arms"][arm]["checkpoint"]:
                raise ValueError("wrong checkpoint")
    write(root/"fit-seal.json",{"protocol":LOCK,"files":files})


def sham(f):
    transformed=f["k"].copy()
    shuffled=np.zeros(len(f["k"]),bool)
    for row in np.flatnonzero(f["ambiguity"] | ((f["age"]>128).sum(axis=-1)>1)):
        for depth in range(1,5):
            sel=np.flatnonzero((f["depth"][row]==depth)&(f["age"][row]>128))
            if len(sel)>1:
                prev=transformed[row,sel].copy()
                transformed[row,sel]=np.roll(prev,1+row%(len(sel)-1),axis=0)
                shuffled[row]|=np.any(prev!=transformed[row,sel])
    return transformed,shuffled


def audit_scores(root,seed):
    lock=json.loads((root/"fit-seal.json").read_text())
    if lock["protocol"]!=LOCK or any(sha(root/k)!=v for k,v in lock["files"].items()):
        raise ValueError("fit seal changed")
    record=json.loads((root/f"fit-{seed}.json").read_text())
    r=json.loads((root/"source-receipt.json").read_text())
    out={"seed":seed,"fit_seal":sha(root/"fit-seal.json"),"domains":{}}
    if sha(root/"count-train.npz")!=r["count_sha256"]:
        raise ValueError("count exposure differs")
    counts=Counts(load(root,"count-train"))
    for name in DOMAINS:
        if sha(root/f"{name}.npz")!=r["sources"][name]["sha256"]:
            raise ValueError("held source differs")
        f=frame(load(root,name),counts)
        right,p,b=f["y"],f["p"],f["b"]
        g=record["baseline"]["gamma"]
        off=f["x"]@record["baseline"]["clause"]
        yhit=right.any(axis=-1)
        nearest=np.argmin(np.where(p,f["age"],1e6),axis=-1)
        ores={"counts":-np.log(b),"lexical":-np.log(predict(
            b,(weights(f["x"][...,:2]@record["baseline"]["lexical"],p)*right).sum(-1),p,g)),
            "clause":-np.log(predict(b,(weights(off,p)*right).sum(-1),p,g)),
            "oracle":-np.log(predict(b,yhit,p,g)),
            "recency":-np.log(predict(b,right[np.arange(len(nearest)),nearest],p,g))}
        grams={}
        for arm in ARMS:
            model=Write()
            model.load_state_dict(torch.load(root/f"seed-{seed}/{arm}.pt",weights_only=True,map_location="cpu"))
            ores[arm]=losses(model,f,off,g,f["prototype"] if arm=="static" else f["k"])
            grams[arm]=geometry(model,f)
        changed,affected=sham(f)
        ores["occurrence_sham"]=losses(model,f,off,g,changed)
        groups,idx=np.unique(f["group"],return_inverse=True)
        masks={"all":np.ones(len(b),bool),"available":yhit,"ambiguous":f["ambiguity"],
               "changed":affected}
        sums={}
        for label,m in masks.items():
            sums[label]={"counts":np.bincount(idx[m],minlength=len(groups)).tolist(),
                         "scores":{a:np.bincount(idx[m],weights=v[m],minlength=len(groups)).tolist()
                                   for a,v in ores.items()}}
        out["domains"][name]={"groups":groups.tolist(),"outcomes":sums,"geometry":grams}
    write(root/f"held-{seed}.json",out)


def summarize(root):
    manifest=sha(root/"fit-seal.json")
    seeds=[json.loads((root/f"held-{seed}.json").read_text()) for seed in SEEDS]
    if any(s["fit_seal"]!=manifest for s in seeds):
        raise ValueError("different held score seals")
    domains={}
    for name in DOMAINS:
        results=[s["domains"][name] for s in seeds]
        table={}
        for label in results[0]["outcomes"]:
            m=[e["outcomes"][label] for e in results]
            totals=np.array(m[0]["counts"])
            if any(x["counts"]!=m[0]["counts"] for x in m):
                raise ValueError("inconsistent dependence units")
            valid=totals>0
            totals=totals[valid]
            observations={a:np.array([r["scores"][a] for r in m])[:,valid] for a in m[0]["scores"]}
            if not len(totals):
                raise ValueError(f"empty result panel: {name}/{label}")
            boot=np.random.default_rng(77383).integers(0,len(totals),size=(5000,len(totals)))
            contrasts={}
            for k,(a,b) in {**CONTROLS,"oracle_over_clause":("clause","oracle")}.items():
                d=observations[a]-observations[b]
                avg=d.mean(axis=0)
                dist=avg[boot].sum(axis=1)/totals[boot].sum(axis=1)
                contrasts[k]={"gain":float(avg.sum()/totals.sum()),
                              "ci95":np.quantile(dist,[.025,.975]).tolist(),
                              "seed_gains":(d.sum(axis=1)/totals.sum()).tolist()}
            table[label]={"targets":int(totals.sum()),"chapters":len(totals),"contrasts":contrasts,
                          "nll":{a:float(v.mean(axis=0).sum()/totals.sum()) for a,v in observations.items()}}
        domains[name]=table
    qualify=all(m["ambiguous"]["targets"]>=200 and m["ambiguous"]["chapters"]>=8
                and m["all"]["contrasts"]["oracle_over_clause"]["gain"]>=.05 for m in domains.values())
    advance=all(m["all"]["contrasts"][k]["gain"]>=.005 and m["all"]["contrasts"][k]["ci95"][0]>0
                and min(m["all"]["contrasts"][k]["seed_gains"])>0
                for m in domains.values() for k in ("occurrence_over_static","occurrence_over_clause"))
    write(root/"summary.json",{"fit_seal":manifest,"qualification":qualify,"advance":advance,"domains":domains})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","seal","score","summary"))
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.mode=="fit":
        fit(a.root,a.seed)
    elif a.mode=="seal":
        seal(a.root)
    elif a.mode=="score":
        audit_scores(a.root,a.seed)
    else:
        summarize(a.root)
