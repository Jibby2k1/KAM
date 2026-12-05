"""Train and evaluate matched contextual memory reads without changing candidate retrieval."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_read import context, inputs, tally, SEEDS
from fit import get, prior, WIDTH
from read_model import likelihood, weights
from reader import ARMS, ContextRead, audit_gradient, fit_long, score_weights

LOCK="421658ef37fb8899fa0d38e364b8a58f25a5f4a22cd4652eaf56b61ffae9b218"
SAFETY="97b0bd774156820db1046901c555f88f69ebffb39e8f7fe23d5e0fe084e102fb"
AUTHORS=("hamilton","madison")
CONTRASTS={"silu_over_exact32":("exact32","silu"),"silu_over_identity":("identity","silu"),
           "silu_over_square":("square","silu"),"identity_over_exact32":("exact32","identity"),
           "exact32_over_fixed":("fixed","exact32"),"outer_sham":("silu_sham","silu")}


def load_safety(earlier,seed):
    anchor=earlier/"fit-seal.json"
    if prior.stamp(anchor)!=SAFETY:
        raise ValueError("safety calibration differs")
    filename=f"fit-{seed}.json"
    seal=json.loads(anchor.read_text())
    path=earlier/filename
    if prior.stamp(path)!=seal["files"][filename]:
        raise ValueError("safety mixture differs")
    return json.loads(path.read_text())["smoothing"]


def prepare(d,train,anchor):
    _,o,p,y,b,m=inputs(d,train,anchor)
    return {"q":d["query"],"k":d["key"],"f":d["long_features"].astype(np.float64)/26,
            "o":o,"p":p,"y":y,"b":b,"m":m,
            "age":d["4096_lag"].reshape(p.shape)}


def combine(frames):
    return {k:np.concatenate([d[k] for d in frames]) for k in frames[0]}


def base_offset(frame,w):
    return frame["o"]+frame["f"]@w


def use_score(model,frame,offset,idx,sham=False):
    q=torch.from_numpy(frame["q"][idx])
    raw=frame["k"][idx]
    if sham:
        raw=raw.copy()
        far=(frame["age"][idx]>128)&frame["p"][idx]
        flat=raw.reshape(-1,raw.shape[-2],raw.shape[-1])
        far=far.reshape(-1,far.shape[-1])
        for row in np.flatnonzero(far.sum(axis=1)>1):
            chosen=np.flatnonzero(far[row])
            flat[row,chosen]=np.roll(flat[row,chosen],1+row%(len(chosen)-1),axis=0)
    k=torch.from_numpy(raw)
    p=torch.from_numpy(frame["p"][idx])
    y=torch.from_numpy(frame["y"][idx])
    logits=torch.from_numpy(offset[idx])+model(q,k)
    return (score_weights(logits,p)*y).sum(dim=-1)


def predict(model,frame,offset,eps,sham=False):
    with torch.inference_mode():
        c=np.concatenate([use_score(model,frame,offset,slice(i,i+16),sham).numpy()
                          for i in range(0,len(offset),16)])
    loss,state=likelihood(frame["b"],c,frame["p"].any(axis=-1),frame["m"],eps)
    return loss,state,c


def represent(model,frame):
    q=frame["q"].reshape(-1,64)[::17]
    with torch.inference_mode():
        emb=model.encode(torch.from_numpy(q)).numpy()
    s=np.linalg.svd(emb-emb.mean(axis=0),compute_uv=False).astype(np.float64)**2
    s/=s.sum()
    positive=s[s>0]
    return {"variance":s.tolist(),"effective_rank":float(np.exp(-(positive*np.log(positive)).sum()))}


def row_geometry(probes,records):
    centered=[]
    for logits in records:
        masked=logits*probes
        row_mean=masked.sum(axis=-1,keepdims=True)/np.maximum(probes.sum(axis=-1,keepdims=True),1)
        centered.append((logits-row_mean)[probes].astype(np.float64))
    amplitude=[float(np.sqrt(np.mean(v*v))) for v in centered]
    correlation=np.corrcoef(centered) if min(amplitude)>0 else None
    return {"row_centered_score_rms":dict(zip(ARMS,amplitude)),
            "cross_arm_score_correlation":None if correlation is None else correlation.tolist()}


def fit(root,old,baseline,safety,seed):
    if prior.stamp(root/"PROTOCOL.md")!=LOCK:
        raise ValueError("registered fit protocol changed")
    eps=load_safety(safety,seed)
    train,anchor,_=context(old,baseline,seed)
    receipt=json.loads((root/"training-source.json").read_text())
    for name,record in receipt.items():
        if prior.stamp(root/f"{name}.npz")!=record["context_sha256"]:
            raise ValueError("context tape changed since capture")
    dev=prepare(get(root,"dev"),train,anchor)
    training=combine([prepare(get(root,name),train,anchor) for name in ("economics","philosophy")])
    if len(training["q"])!=1024 or len(dev["q"])!=512:
        raise ValueError("wrong matched exposure")
    choose=fit_long(dev["f"],dev["o"],dev["p"],dev["y"],dev["b"],dev["m"],eps)
    ts=base_offset(training,choose)
    ds=base_offset(dev,choose)
    reference_cache=(weights(ds,dev["p"])*dev["y"]).sum(axis=-1)
    reference=likelihood(dev["b"],reference_cache,dev["p"].any(axis=-1),dev["m"],eps)[0].mean()
    folder=root/f"seed-{seed}"
    folder.mkdir()
    result={}
    for arm in ARMS:
        torch.manual_seed(seed+521)
        model=ContextRead(arm)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
        start=represent(model,dev)
        best=1e8
        history=[]
        for epoch in range(6):
            if epoch:
                batch_order=np.random.default_rng(seed+50027+epoch).permutation(len(ts))
                for i in range(0,len(ts),16):
                    idx=batch_order[i:i+16]
                    c=use_score(model,training,ts,idx)
                    _,deriv=likelihood(training["b"][idx],c.detach().numpy(),training["p"][idx].any(axis=-1),training["m"][idx],eps,True)
                    opt.zero_grad(set_to_none=True)
                    c.backward(torch.from_numpy(deriv/c.numel()))
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                    opt.step()
            loss=float(predict(model,dev,ds,eps)[0].mean())
            if not epoch and abs(loss-reference)>1e-12:
                raise ValueError("shared initialization no longer matches exact32")
            history.append({"epoch":epoch,"dev_nll":loss,"score_gain":float(4*model.gain.detach().tanh())})
            if loss<best:
                best=loss
                chosen=epoch
                path=folder/f"{arm}.pt"
                torch.save(model.state_dict(),path)
        loaded=torch.load(path,weights_only=True,map_location="cpu")
        model.load_state_dict(loaded)
        result[arm]={"selected_epoch":chosen,"history":history,"checkpoint":prior.stamp(path),
                     "initial_geometry":start,"selected_geometry":represent(model,dev),
                     "parameters":sum(p.numel() for p in model.parameters())}
    out={"protocol":LOCK,"safety_seal":SAFETY,"seed":seed,"epsilon":eps,"long_coefficients":choose.tolist(),
         "reference_dev_nll":float(reference),"training_targets_per_pass":len(ts)*WIDTH,"epochs":5,
         "gradient_audit":audit_gradient(),"arms":result}
    prior.write(root/f"fit-{seed}.json",out)


def seal(root):
    manifests=("PROTOCOL.md","training-source.json","held-source.json")
    files={name:prior.stamp(root/name) for name in manifests}
    for seed in SEEDS:
        name=f"fit-{seed}.json"
        f=json.loads((root/name).read_text())
        if f["protocol"]!=LOCK or f["safety_seal"]!=SAFETY or f["seed"]!=seed:
            raise ValueError("fit receipt differs from protocol")
        files[name]=prior.stamp(root/name)
        for arm in ARMS:
            path=f"seed-{seed}/{arm}.pt"
            files[path]=prior.stamp(root/path)
            if files[path]!=f["arms"][arm]["checkpoint"]:
                raise ValueError("checkpoint differs from selected fit")
    prior.write(root/"fit-seal.json",{"protocol":LOCK,"files":files})


def score(root,old,baseline,safety,seed):
    lock=json.loads((root/"fit-seal.json").read_text())
    if lock["protocol"]!=LOCK or any(prior.stamp(root/k)!=v for k,v in lock["files"].items()):
        raise ValueError("fit seal no longer matches frozen artifacts")
    source=json.loads((root/"held-source.json").read_text())
    f=json.loads((root/f"fit-{seed}.json").read_text())
    train,anchor,_=context(old,baseline,seed)
    eps=load_safety(safety,seed)
    records={}
    for author in AUTHORS:
        name=f"{author}.npz"
        if prior.stamp(root/name)!=source[author]["context_sha256"]:
            raise ValueError("held tape differs")
        data=get(root,author)
        frame=prepare(data,train,anchor)
        p=frame["p"]
        allowed=p.any(axis=-1)
        y=frame["y"]
        b,m=frame["b"],frame["m"]
        hit=(p&y).any(axis=-1)
        mixed=hit&np.any(p&~y,axis=-1)
        o=frame["o"]
        x=base_offset(frame,np.asarray(f["long_coefficients"]))
        c_fixed=(weights(o,p)*y).sum(axis=-1)
        c_long=(weights(x,p)*y).sum(axis=-1)
        fixed,_=likelihood(b,c_fixed,allowed,m,eps)
        long,state=likelihood(b,c_long,allowed,m,eps)
        losses={"fixed":fixed,"exact32":long}
        observations={"correct_cache_mass_exact32":float(c_long[hit].mean())}
        sample=np.arange(0,len(b),13)
        geometry_scores=[]
        for arm in ARMS:
            model=ContextRead(arm)
            path=root/f"seed-{seed}/{arm}.pt"
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            l,trust,cache=predict(model,frame,x,eps)
            with torch.inference_mode():
                geometry_scores.append(model(torch.from_numpy(frame["q"][sample]),torch.from_numpy(frame["k"][sample])).numpy())
            losses[arm]=l
            direct=(1-eps)*((1-.75*state*allowed)*b+.75*state*allowed*cache)+eps*m
            immediate=long+np.log(direct)
            observations[arm]={"correct_cache_mass":float(cache[hit].mean()),
                "immediate_gain":float(immediate.mean()),"state_gain":float((-np.log(direct)-l).mean()),
                "selected_held_geometry":represent(model,frame)}
            if arm=="silu":
                losses["silu_sham"]=predict(model,frame,x,eps,True)[0]
        oracle=(1-eps)*((1-.75*state*allowed)*b+.75*state*hit)+eps*m
        observations["hindsight_headroom_fixed_trust"]=float((long+np.log(oracle)).mean())
        panels={"all":np.ones_like(allowed),"mixed":mixed,"target_absent":~hit,"has_long_match":np.any(frame["f"][...,0]>0,axis=-1)}
        records[author]={"tallies":tally(data,losses,panels),"observations":observations,
                         "score_geometry":row_geometry(p[sample],geometry_scores),
                         "tape_sha256":source[author]["context_sha256"]}
    prior.write(root/f"held-{seed}.json",{"seed":seed,"fit_seal":prior.stamp(root/"fit-seal.json"),"authors":records})


def aggregate(root):
    received=[json.loads((root/f"held-{seed}.json").read_text()) for seed in SEEDS]
    digest=prior.stamp(root/"fit-seal.json")
    if any(r["fit_seal"]!=digest for r in received):
        raise ValueError("differing fit seals")
    records={}
    for a in AUTHORS:
        rs=[r["authors"][a] for r in received]
        if len({r["tape_sha256"] for r in rs})!=1:
            raise ValueError("mismatched held tapes")
        panels={}
        for name in rs[0]["tallies"]:
            rows=[r["tallies"][name] for r in rs]
            counts=np.asarray(rows[0]["counts"])
            if any(r["counts"]!=rows[0]["counts"] or r["meetings"]!=rows[0]["meetings"] for r in rows):
                raise ValueError("mismatched held essay denominators")
            valid=counts>0
            n=counts[valid]
            draws=np.random.default_rng(31971).integers(0,len(n),(5000,len(n)))
            sums={k:np.array([r["sums"][k] for r in rows])[:,valid] for k in rows[0]["sums"]}
            contrast={}
            for k,(ref,model) in CONTRASTS.items():
                d=sums[ref]-sums[model]
                gain=d.mean(axis=0)
                boot=gain[draws].sum(axis=1)/n[draws].sum(axis=1)
                contrast[k]={"gain":float(gain.sum()/n.sum()),"ci95":np.quantile(boot,[.025,.975]).tolist(),
                             "seed_gains":(d.sum(axis=1)/n.sum()).tolist()}
            panels[name]={"bytes":int(n.sum()),"essays":len(n),"contrasts":contrast,
                          "nll":{k:float(v.mean(axis=0).sum()/n.sum()) for k,v in sums.items()}}
        records[a]=panels
    advance=all(r["all"]["contrasts"][k]["gain"]>=.005 and r["all"]["contrasts"][k]["ci95"][0]>0
                and min(r["all"]["contrasts"][k]["seed_gains"])>0
                for r in records.values() for k in ("silu_over_exact32","silu_over_identity"))
    prior.write(root/"summary.json",{"fit_seal":digest,"authors":records,"advance":advance})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","seal","score","summary"))
    for name in ("root","old","baseline","safety"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",choices=SEEDS,type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.mode=="fit":
        fit(a.root,a.old,a.baseline,a.safety,a.seed)
    elif a.mode=="seal":
        seal(a.root)
    elif a.mode=="score":
        score(a.root,a.old,a.baseline,a.safety,a.seed)
    else:
        aggregate(a.root)
