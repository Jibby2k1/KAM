"""Cross the frozen training and deployment experts with matched write heads."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from occurrence import ARMS, SEEDS, Counts, Write, frame, geometry, load, read, weights
from prepare import sha, write
from frozen_compare import verified

LOCK="e25f72501d991a083fad090a4d5145f158b4df99301edaf13a271393e3bcb67b"
DOMAINS=("bronte","wells","thoreau")
BASES=("counts","decoder")
GATE=.03324692364810315
DIFFS={
    "decoder_train_occurrence":("decoder_occurrence","counts_occurrence"),
    "decoder_occurrence_over_fixed":("decoder_occurrence","fixed"),
    "decoder_occurrence_over_static":("decoder_occurrence","decoder_static"),
    "decoder_train_static":("decoder_static","counts_static"),
    "fixed_cache_gain":("fixed","native"),
    "rotation_cost":("decoder_occurrence","decoder_occurrence_sham"),
}


def validated_slice(root,name):
    doc=json.loads((root/"source-receipt.json").read_text())
    if sha(root/f"{name}.npz")!=doc["sources"][name]["sha256"]:
        raise ValueError(f"changed {name} data")
    return load(root,name)


def reference_checks(prior):
    r=json.loads((prior/"source-receipt.json").read_text())
    if sha(prior/"count-train.npz")!=r["count_sha256"]:
        raise ValueError("smoothed count exposure changed")
    s=json.loads((prior/"fit-seal.json").read_text())
    for name,digest in s["files"].items():
        if sha(prior/name)!=digest:
            raise ValueError("original fitted comparator changed")
    fresh=json.loads((prior/"frozen-summary.json").read_text())
    if fresh["dev_calibrated_memory_weight"]!=GATE or fresh["protocol_fit_seal"]!=sha(prior/"fit-seal.json"):
        raise ValueError("baseline cache calibration changed")
    return np.asarray(json.loads((prior/"fit-881431.json").read_text())["baseline"]["clause"])


def make(root,name,count,coeff):
    f=frame(validated_slice(root,name),count)
    f["offset"]=f["x"]@coeff
    f["fixed_hit"]=(weights(f["offset"],f["p"])*f["y"]).sum(-1)
    f["base"]={"counts":f["b"],"decoder":verified(root,name)}
    return f


def combine(base,cache,eligible):
    amount=GATE*eligible
    return -np.log((1-amount)*base+amount*cache)


def fit_reference(f):
    valid=f["p"].any(-1)
    return {n:float(combine(b,f["fixed_hit"],valid).mean()) for n,b in f["base"].items()}


def caches(model,f,key):
    out=[]
    with torch.inference_mode():
        for i in range(0,len(f["offset"]),1024):
            idx=slice(i,i+1024)
            v,_=read(model,f,f["offset"],idx,key)
            out.append(v.numpy())
    return np.concatenate(out)


def training(root,previous,seed):
    if sha(root/"PROTOCOL.md")!=LOCK:
        raise ValueError("locked protocol changed")
    coeff=reference_checks(previous)
    count=Counts(load(previous,"count-train"))
    train=make(previous,"fit",count,coeff)
    dev=make(previous,"dev",count,coeff)
    refs=fit_reference(dev)
    folder=root/f"seed-{seed}"
    folder.mkdir()
    out={"protocol":LOCK,"seed":seed,"old_fit_seal":sha(previous/"fit-seal.json"),
         "frozen_training_receipt":sha(previous/"frozen-fit.json"),"frozen_dev_receipt":sha(previous/"frozen-dev.json"),
         "targets_per_pass":len(train["b"]),"development_targets":len(dev["b"]),"references":refs,"fits":{}}
    learning={}
    for base in BASES:
        for arm in ARMS:
            torch.manual_seed(seed+641)
            model=Write()
            opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.01)
            key="prototype" if arm=="static" else "k"
            path=folder/f"{base}_{arm}.pt"
            best=np.inf
            history=[]
            train_history=[]
            start=model.shared.weight.detach().clone()
            for j in range(6):
                if j:
                    order=np.random.default_rng(seed*3+j).permutation(len(train["b"]))
                    for i in range(0,len(order),1024):
                        idx=order[i:i+1024]
                        c,valid=read(model,train,train["offset"],idx,train[key])
                        at=GATE*valid.to(dtype=c.dtype)
                        b=torch.from_numpy(train["base"][base][idx])
                        opt.zero_grad(set_to_none=True)
                        (-(b*(1-at)+at*c).log().mean()).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                train_cache=caches(model,train,train[key])
                train_nll=float(combine(train["base"][base],train_cache,train["p"].any(-1)).mean())
                train_history.append({"epoch":j,"train_nll":train_nll,
                                     "projection_displacement":float(torch.linalg.vector_norm(model.shared.weight.detach()-start))})
                cache=caches(model,dev,dev[key])
                valid=dev["p"].any(-1)
                by_base={n:float(combine(b,cache,valid).mean()) for n,b in dev["base"].items()}
                if j==0 and any(abs(by_base[n]-refs[n])>1e-12 for n in BASES):
                    raise ValueError("zero residual does not reproduce common fixed read")
                history.append({"epoch":j,"dev":by_base,"score_gain":float(4*model.gain.detach().tanh()),
                                "query_geometry":geometry(model,dev)})
                if by_base[base]<best:
                    best=by_base[base]
                    chosen=j
                    torch.save(model.state_dict(),path)
            learning[f"{base}_{arm}"]=train_history
            out["fits"][f"{base}_{arm}"]={"chosen":chosen,"checkpoint":sha(path),"history":history,
                                        "parameters":sum(p.numel() for p in model.parameters())}
    write(root/f"fit-{seed}.json",out)
    write(root/f"learning-{seed}.json",{"seed":seed,"arms":learning})


def lock_models(root):
    manifest={k:sha(root/k) for k in ("PROTOCOL.md","source-receipt.json")}
    for seed in SEEDS:
        name=f"fit-{seed}.json"
        f=json.loads((root/name).read_text())
        if f["protocol"]!=LOCK or f["seed"]!=seed:
            raise ValueError("bad protocol fit")
        manifest[name]=sha(root/name)
        for arm,receipt in f["fits"].items():
            member=f"seed-{seed}/{arm}.pt"
            manifest[member]=sha(root/member)
            if manifest[member]!=receipt["checkpoint"]:
                raise ValueError("selected checkpoint differs")
    write(root/"fit-seal.json",{"protocol":LOCK,"files":manifest})


def rotated(f):
    """Rotate only visible far key vectors inside equal suffix-depth groups."""
    copy=f["k"].copy()
    effect=np.zeros(len(copy),bool)
    for row in np.flatnonzero((f["age"]>128).sum(axis=-1)>1):
        for depth in range(1,5):
            ids=np.flatnonzero((f["age"][row]>128)&(f["depth"][row]==depth))
            if len(ids)>1:
                v=copy[row,ids].copy()
                copy[row,ids]=np.roll(v,1+row%(len(ids)-1),axis=0)
                effect[row]|=np.any(v!=copy[row,ids])
    return copy,effect


def score_geometry(cache,f):
    valid=f["p"].any(-1)
    right=f["y"].any(-1)
    return {"correct_mass_when_retrievable":float(cache[right].mean()),
            "cache_mass_rms_change":float(np.sqrt(np.mean((cache[valid]-f["fixed_hit"][valid])**2)))}


def empirical(root,prior,seed):
    lock=json.loads((root/"fit-seal.json").read_text())
    if lock["protocol"]!=LOCK or any(sha(root/k)!=v for k,v in lock["files"].items()):
        raise ValueError("sealed inputs changed")
    coeff=reference_checks(prior)
    count=Counts(load(prior,"count-train"))
    receipt={"seed":seed,"fit_seal":sha(root/"fit-seal.json"),"domains":{}}
    for name in DOMAINS:
        f=make(root,name,count,coeff)
        valid=f["p"].any(-1)
        rt=f["y"].any(-1)
        k_alt,changed=rotated(f)
        cache={"fixed":f["fixed_hit"]}
        geom={}
        for base in BASES:
            for arm in ARMS:
                key="prototype" if arm=="static" else "k"
                kind=f"{base}_{arm}"
                model=Write()
                model.load_state_dict(torch.load(root/f"seed-{seed}/{kind}.pt",weights_only=True,map_location="cpu"))
                cache[kind]=caches(model,f,f[key])
                geom[kind]={**score_geometry(cache[kind],f),"query_geometry":geometry(model,f)}
                if kind=="decoder_occurrence":
                    cache["decoder_occurrence_sham"]=caches(model,f,k_alt)
        group,ids=np.unique(f["group"],return_inverse=True)
        masks={"all":np.ones_like(valid),"supported":rt,"unsupported":~rt,
               "ambiguous":f["ambiguity"],"changed_context":changed}
        output={}
        for base,b in f["base"].items():
            losses={k:combine(b,c,valid) for k,c in cache.items()}
            losses["native"]=-np.log(b)
            losses["oracle"]=combine(b,rt,valid)
            panels={}
            for part,m in masks.items():
                panels[part]={"counts":np.bincount(ids[m],minlength=len(group)).tolist(),
                              "sums":{n:np.bincount(ids[m],weights=l[m],minlength=len(group)).tolist()
                                      for n,l in losses.items()}}
            output[base]=panels
        receipt["domains"][name]={"groups":group.tolist(),"geometry":geom,"evaluation":output,
                                  "decoder_receipt":sha(root/f"frozen-{name}.json")}
    write(root/f"held-{seed}.json",receipt)


def compare(parts,diffs):
    counts=np.array(parts[0]["counts"])
    if any(p["counts"]!=parts[0]["counts"] for p in parts):
        raise ValueError("nonmatching held denominators")
    act=counts>0
    n=counts[act]
    if not len(n):
        return {"chapters":0,"targets":0}
    arrays={a:np.array([p["sums"][a] for p in parts])[:,act] for a in parts[0]["sums"]}
    draw=np.random.default_rng(22531).integers(0,len(n),size=(5000,len(n)))
    out={"chapters":len(n),"targets":int(n.sum()),
         "loss":{a:float(v.mean(axis=0).sum()/n.sum()) for a,v in arrays.items()},"contrasts":{}}
    for name,(new,base) in diffs.items():
        difference=arrays[base]-arrays[new]
        mean=difference.mean(axis=0)
        dist=mean[draw].sum(axis=1)/n[draw].sum(axis=1)
        out["contrasts"][name]={"gain":float(mean.sum()/n.sum()),"ci95":np.quantile(dist,[.025,.975]).tolist(),
                                "seed_gains":(difference.sum(axis=1)/n.sum()).tolist()}
    return out


def summarize(root):
    acc=[json.loads((root/f"held-{seed}.json").read_text()) for seed in SEEDS]
    f=sha(root/"fit-seal.json")
    if any(t["fit_seal"]!=f for t in acc):
        raise ValueError("differing fit seals")
    all_domains={}
    for domain in DOMAINS:
        r=[t["domains"][domain] for t in acc]
        if any(t["groups"]!=r[0]["groups"] or t["decoder_receipt"]!=r[0]["decoder_receipt"] for t in r):
            raise ValueError("evaluation sources changed between fits")
        entry={b:{panel:compare([t["evaluation"][b][panel] for t in r],DIFFS)
                  for panel in r[0]["evaluation"][b]}
               for b in BASES}
        d=r[0]["evaluation"]["decoder"]["all"]
        contrast_records=[]
        for t in r:
            a=t["evaluation"]["decoder"]["all"]
            b=t["evaluation"]["counts"]["all"]
            if a["counts"]!=b["counts"]:
                raise ValueError("different expert scoring panels")
            n="decoder_occurrence"
            ref="counts_occurrence"
            delta=np.asarray(a["sums"][ref])-a["sums"][n]-np.asarray(b["sums"][ref])+b["sums"][n]
            contrast_records.append({"counts":a["counts"],"sums":{"diff":delta.tolist(),"zero":np.zeros_like(delta).tolist()}})
        entry["expert_interaction"]=compare(contrast_records,{"double_difference":("zero","diff")})["contrasts"]["double_difference"]
        all_domains[domain]=entry
    flag=lambda c:c["gain"]>=.005 and c["ci95"][0]>0 and min(c["seed_gains"])>0
    first=all(flag(r["decoder"]["all"]["contrasts"]["decoder_train_occurrence"]) for r in all_domains.values())
    passes=all(flag(r["decoder"]["all"]["contrasts"][k]) for r in all_domains.values()
               for k in ("decoder_train_occurrence","decoder_occurrence_over_fixed","decoder_occurrence_over_static"))
    write(root/"summary.json",{"fit_seal":f,"primary_advances":first,"practical_advances":passes,"domains":all_domains})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","seal","score","summary"))
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("--seed",choices=SEEDS,type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.mode=="fit":
        training(a.root,a.previous,a.seed)
    elif a.mode=="seal":
        lock_models(a.root)
    elif a.mode=="score":
        empirical(a.root,a.previous,a.seed)
    else:
        summarize(a.root)
