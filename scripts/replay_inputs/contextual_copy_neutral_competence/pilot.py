"""Bounded known-code continuation of the locked four-layout rotary experiment."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time, time

import numpy as np


ROOT=Path(__file__).resolve().parent


def sources(paths):
    sys.path.insert(0,str(paths.e132))
    import digit_factorial as fac
    pins=fac.read(ROOT/"execution-lock.json")
    for label,base in (("pilot",ROOT),("E132",paths.e132)):
        fac.require(all(fac.digest(base/k)==v for k,v in pins[label].items()),f"{label} source lock differs")
    cfg=fac.read(ROOT/"protocol.json")
    e132=fac.load_inputs(paths.parent,paths.prior)
    fac.require(cfg["seeds"]==[e132["training"]["seeds"][i] for i in cfg["seed_indices"]],
                "Pilot seed index changes")
    return fac,cfg,e132


def keys(cfg,e132):
    return [(s,a) for s in cfg["seeds"] for a in e132["arms"]]


def label(key):
    seed,arm=key
    return f"{arm}-{seed}"


def reserve(paths,fac,m):
    seen=fac.prior_body_sets(paths.parent,paths.prior)
    original=paths.e132/"locked-v1"
    for part in m["arrays"]:
        archive=fac.open_data(original,m,part)
        seen.update(map(bytes,archive["body"]))
    return seen


def exact_optimizer(torch,left,right):
    def equal(x,y):
        if isinstance(x, torch.Tensor):
            return isinstance(y,torch.Tensor) and x.dtype==y.dtype and torch.equal(x,y)
        if isinstance(x,dict):
            return isinstance(y,dict) and x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
        if isinstance(x,(tuple,list)):
            return type(x)==type(y) and len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y,strict=True))
        return type(x)==type(y) and x==y
    return equal(left,right)


def resume(paths,fac,cfg,e132,up,key,manifest_sha,original_pins):
    old=up[2]
    torch=old.torch
    seed,_=key
    tr=e132["training"]
    prefix=paths.e132/"locked-v1"/"fits"/label(key)/f'{cfg["base_age"]}.pt'
    fac.require(fac.digest(prefix)==original_pins[label(key)],"Source model or optimizer bytes differ")
    saved=torch.load(prefix,map_location="cpu",weights_only=True)
    fac.require(saved["step"]==cfg["base_age"] and saved["manifest_sha256"]==manifest_sha,"Resume origin differs")
    model=fac.make(up,seed).train()
    model.load_state_dict(saved["model"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=tr["lr"],weight_decay=tr["weight_decay"],
                                foreach=False,fused=False)
    optimizer.load_state_dict(saved["optimizer"])
    fac.require(exact_optimizer(torch,model.state_dict(),saved["model"]) and
                exact_optimizer(torch,optimizer.state_dict(),saved["optimizer"]),"Resume state tensor changed")
    fac.require(all(g["lr"]==tr["lr"] and g["weight_decay"]==tr["weight_decay"] and
                    g["foreach"] is False and g["fused"] is False for g in optimizer.param_groups),
                "AdamW schedule changed")
    steps=[int(v["step"].item()) for v in optimizer.state.values()]
    fac.require(len(steps)==len(list(model.parameters())) and set(steps)=={cfg["base_age"]},
                "Optimizer step state differs")
    return model,optimizer


def freeze(paths,fac,cfg,e132,up):
    work=paths.work
    fac.require(not work.exists(),"Pilot directory exists")
    orig=paths.e132/"locked-v1"
    man=fac.manifest(orig,up)
    sha=fac.digest(orig/"manifest.json")
    admission=fac.check_fits(orig,man,e132)
    selected={}
    for key in keys(cfg,e132):
        k=label(key)
        receipt=orig/"fits"/k/"receipt.json"
        fac.require(fac.digest(receipt)==admission[k],"Source receipt changed")
        selected[k]=fac.read(receipt)["trace"][str(cfg["base_age"])]["sha256"]
    _,known_i,_=fac.grid(e132)
    known=known_i+4
    streams=cfg["streams"]
    seen=reserve(paths,fac,man)
    prior_count=len(seen)
    arrays={f"train-{s}":fac.case_data(e132,cfg["additional_updates"]*cfg["batch"],s,streams["fit"],known)
            for s in cfg["seeds"]}
    for part in ("calibration","assessment"):
        arrays[part]={"body":fac.make_body(e132,cfg["bodies_per_panel"],fac.rng_pair(e132,*streams[part]))}
    records={}
    work.mkdir(mode=0o700)
    for k,v in arrays.items():
        b=v["body"]
        rowset=set(map(bytes,b))
        fac.require(len(rowset)==len(b) and not seen & rowset and
                    np.all(b[:,0]==e132["tokens"]["marker"]) and np.all(b[:,1:]<8),"Invalid or overlapping body")
        seen.update(rowset)
        p=work/f"{k}.npz"
        with p.open("xb") as stream:
            np.savez(stream,**v)
        result={"sha256":fac.digest(p),"body_sha256":sha256(b.tobytes()).hexdigest(),"bodies":len(b)}
        if "delays" in v:
            d,n=np.unique(v["delays"],return_counts=True)
            fac.require(np.array_equal(d,known) and np.ptp(n)<=1,"Continuation exposure differs")
            result["counts"]=dict(zip(map(int,d),map(int,n),strict=True))
            for arm in e132["arms"].values():
                x=fac.encode(b,v["delays"].astype(np.int64),arm,e132["tokens"])
                y=x[np.arange(len(b)),47-v["delays"].astype(np.int64)]
                fac.require(np.array_equal(b,x[:,:45]) and np.array_equal(y,v["answers"]),"Paired targets differ")
        records[k]=result
    fac.write(work/"manifest.json",{"execution_sha256":fac.digest(ROOT/"execution-lock.json"),
          "source_manifest_sha256":sha,"prior_fit_admission":{k:admission[k] for k in selected},
          "resume_file_pins":selected,"archives":records,"known_lags":known.tolist(),
          "prior_distinct_body_reservations":prior_count,"new_distinct_bodies":len(seen)-prior_count,
          "runtime":up[2].runtime(),"fit_steps":0,"scoring_calls":0})
    print("Sealed fresh continuation data, separate known-only panels and the eight matched resume origins.",flush=True)


def read_manifest(paths,fac,up):
    m=fac.read(paths.work/"manifest.json")
    fac.require(m["execution_sha256"]==fac.digest(ROOT/"execution-lock.json") and m["runtime"]==up[2].runtime(),
                "Pilot freeze or runtime lock differs")
    return m


def pilot_data(paths,fac,m,key):
    p=paths.work/f"{key}.npz"
    fac.require(fac.digest(p)==m["archives"][key]["sha256"],"Pilot array differs")
    with np.load(p,allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def fit(paths,fac,cfg,e132,up,key):
    m=read_manifest(paths,fac,up)
    seed,arm=key
    torch=up[2].torch
    n=cfg["additional_updates"]
    name=f"train-{seed}"
    raw=pilot_data(paths,fac,m,name)
    x=fac.encode(raw["body"],raw["delays"].astype(np.int64),e132["arms"][arm],e132["tokens"])
    xx=torch.from_numpy(x).long().reshape(n,cfg["batch"],48)
    y=torch.from_numpy(raw["answers"]).long().reshape(n,cfg["batch"])
    def at_resume():
        return resume(paths,fac,cfg,e132,up,key,m["source_manifest_sha256"],m["resume_file_pins"])
    model_a,adam_a=at_resume()
    model_b,adam_b=at_resume()
    before=up[2].init_hash(model_a)
    # Independent torch.load calls above keep the two mutable optimizer states disjoint.
    losses=[up[2].update(net,adam,xx[0],y[0]) for net,adam in ((model_a,adam_a),(model_b,adam_b))]
    fac.require(losses[0]==losses[1] and np.isfinite(losses[0]) and
                exact_optimizer(torch,model_a.state_dict(),model_b.state_dict()) and
                exact_optimizer(torch,adam_a.state_dict(),adam_b.state_dict()),"Resume parity misses")
    probe={"before_model_sha256":before,"after_model_sha256":up[2].init_hash(model_a),
            "loss":losses[0],"model_bitwise":True,"optimizer_state_bitwise":True,
            "model_tensors":len(model_a.state_dict()),"optimizer_parameter_slots":len(adam_a.state)}
    del model_a,model_b,adam_a,adam_b
    model,adam=at_resume()
    fac.require(up[2].init_hash(model)==before,"Production continuation did not begin at the base")
    out=paths.work/"fits"
    out.mkdir(exist_ok=True)
    final=out/label(key)
    fac.require(not final.exists(),"Continuation has already closed")
    start=time()
    w,c=perf_counter(),process_time()
    for j in range(n):
        fac.require(np.isfinite(up[2].update(model,adam,xx[j],y[j])),"Training became nonfinite")
    elapsed={"wall_seconds":perf_counter()-w,"cpu_seconds":process_time()-c}
    steps={int(v["step"].item()) for v in adam.state.values()}
    fac.require(steps=={cfg["final_age"]},"Final optimizer steps fail")
    with TemporaryDirectory(dir=out,prefix=".fit-") as tmp:
        d=Path(tmp)
        pt=d/f'{cfg["final_age"]}.pt'
        pin=fac.digest(paths.work/"manifest.json")
        torch.save({"model":model.state_dict(),"optimizer":adam.state_dict(),"step":cfg["final_age"],
                    "pilot_manifest_sha256":pin},pt)
        fac.write(d/"receipt.json",{"model":label(key),"seed":seed,"arm":arm,"manifest_sha256":pin,
                  "resumed_sha256":m["resume_file_pins"][label(key)],"new_model_sha256":fac.digest(pt),
                  "age":cfg["final_age"],"added_updates":n,"opened":[name],
                  "train_sha256":m["archives"][name]["sha256"],"train_token_visits":n*cfg["batch"]*48,
                  "one_batch_resume_parity":probe,"time":elapsed,"start_epoch":start,"end_epoch":time()})
        d.rename(final)
    print("Closed",label(key),flush=True)


def wave(paths,fac,cfg,e132):
    fac.require(paths.run_log is not None,"Fit wave needs a fresh log path")
    log=paths.run_log
    log.mkdir()
    jobs=keys(cfg,e132)
    start=time()
    fac.write(log/"start.json",{"workers":2,"job_order":list(map(label,jobs)),"started":start})
    def run(key):
        cmd=[sys.executable,"-B",str(ROOT/"pilot.py"),"fit","--seed",str(key[0]),"--arm",key[1]]
        for name in ("parent","prior","geometry","e132","work"):
            cmd.extend((f"--{name}",str(getattr(paths,name))))
        begin=time()
        with (log/f"{label(key)}.log").open("x") as f:
            status=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=False).returncode
        print(label(key),status,flush=True)
        return {"key":label(key),"exit":status,"start":begin,"end":time()}
    with ThreadPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(run,jobs))
    fac.write(log/"finish.json",{"jobs":records,"max_workers":2,"elapsed":time()-start})
    fac.require(all(v["exit"]==0 for v in records),"Fit wave failed")


def admit(paths,fac,cfg,e132,m):
    admitted={}
    for key in keys(cfg,e132):
        k=label(key)
        path=paths.work/"fits"/k
        r=fac.read(path/"receipt.json")
        train=f"train-{key[0]}"
        fac.require(r["model"]==k and r["opened"]==[train] and
                    r["added_updates"]==cfg["additional_updates"] and r["age"]==cfg["final_age"] and
                    r["resumed_sha256"]==m["resume_file_pins"][k] and
                    r["new_model_sha256"]==fac.digest(path/f'{cfg["final_age"]}.pt') and
                    r["train_sha256"]==m["archives"][train]["sha256"] and
                    r["manifest_sha256"]==fac.digest(paths.work/"manifest.json") and
                    r["one_batch_resume_parity"]["model_bitwise"] and
                    r["one_batch_resume_parity"]["optimizer_state_bitwise"],"Continuation receipt differs")
        admitted[k]=fac.digest(path/"receipt.json")
    return admitted


def eval_bank(paths,fac,cfg,e132,up,m,part):
    old=up[2]
    torch=old.torch
    b=pilot_data(paths,fac,m,part)["body"]
    known=np.asarray(m["known_lags"])
    lags=np.arange(4,36)
    candidates=b[:,47-lags]
    y=candidates[:,known-4].T
    ids=np.arange(len(b))
    gold=np.arange(len(known))
    notice={}
    t0,c0=perf_counter(),process_time()
    for key in keys(cfg,e132):
        k=label(key)
        seed,arm=key
        for age in (cfg["base_age"],cfg["final_age"]):
            if age==cfg["base_age"]:
                net,_=resume(paths,fac,cfg,e132,up,key,m["source_manifest_sha256"],m["resume_file_pins"])
            else:
                base=paths.work/"fits"/k
                source=torch.load(base/f"{age}.pt",map_location="cpu",weights_only=True)
                fac.require(source["step"]==age and
                            source["pilot_manifest_sha256"]==fac.digest(paths.work/"manifest.json"),"Current source detached")
                net=fac.make(up,seed)
                net.load_state_dict(source["model"])
            net.eval()
            start=old.init_hash(net)
            forecasts=[]
            for lag in known:
                x=fac.encode(b,np.full(len(b),lag),e132["arms"][arm],e132["tokens"])
                fac.require(np.array_equal(b,x[:,:45]),"Probe changed earlier tokens")
                rows=torch.from_numpy(x).long()
                with torch.inference_mode():
                    p=[net(sample)[:,-1,:8].softmax(-1).cpu().numpy()
                       for sample in rows.split(cfg["evaluation_batch"])]
                forecasts.append(np.concatenate(p))
            p=np.stack(forecasts)
            fac.require(p.shape==(24,256,8) and np.isfinite(p).all() and start==old.init_hash(net),
                        "Numeric forward or model state different")
            coupling=p[gold[:,None,None],ids[None,:,None],candidates[None,:,:]].astype(np.float64)-.125
            notice[f"{k}:{age}"]=(coupling,p.argmax(2)==y)
        print(part,k,flush=True)
    counts=np.stack([(y==i).sum(axis=0) for i in range(8)])
    oracle_right=np.max(counts,axis=0)
    timing={"wall_seconds":perf_counter()-t0,"cpu_seconds":process_time()-c0,
            "calls":len(notice)*len(known)*len(b)//cfg["evaluation_batch"],
            "token_visits":len(notice)*len(known)*len(b)*48,
            "workers":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads()}
    fac.require(timing["calls"]==1536 and timing["token_visits"]==4718592,"Unexpected work")
    return notice,{"right":int(oracle_right.sum()),"evaluated":int(y.size)},timing


def select(fac,m,profiles):
    known=m["known_lags"]
    chosen={}
    for k,values in profiles.items():
        fac.require(len(values)==len(known) and all(len(row)==32 for row in values),"Profile layout changed")
        chosen[k]=[min([v for v in range(4,36) if v!=d],key=lambda x:(-p[x-4],x))
                   for d,p in zip(known,values,strict=True)]
    return chosen


def population_oracle(n=24,vocab=8):
    def bounded(cap):
        counts=[1]+[0]*n
        for _ in range(vocab):
            counts=[sum(comb(i,k)*counts[i-k] for k in range(min(cap,i)+1)) for i in range(n+1)]
        return counts[n]
    terms=vocab**n
    return Fraction(sum(terms-bounded(k) for k in range(n)),n*terms)


def analyze(scored,chosen,fac,cfg,e132,m):
    fit_points=cfg["seeds"]
    n=cfg["bodies_per_panel"]
    rr=np.random.default_rng(cfg["bootstrap"]["seed"])
    draws=cfg["bootstrap"]["draws"]
    si=rr.integers(len(fit_points),size=(draws,len(fit_points)))
    bi=rr.integers(n,size=(draws,n))
    known=np.asarray(m["known_lags"])
    ind=np.arange(len(known))
    def stat(x):
        d=np.concatenate([x[s[:,:,None],b[:,None,:]].mean((1,2))
                         for s,b in zip(np.array_split(si,32),np.array_split(bi,32),strict=True)])
        return {"mean":float(np.mean(x)),"ci95":np.quantile(d,[.025,.975]).tolist(),"seeds":x.mean(axis=1).tolist()}
    def metrics(name,age):
        ps=[]
        for s in fit_points:
            k=f"{name}-{s}:{age}"
            x,right=scored[k]
            req=x[ind,:,known-4]
            wrong=x[ind,:,np.asarray(chosen[k])-4]
            ps.append(np.stack([right.mean(0),req.mean(0),wrong.mean(0),(req-wrong).mean(0)]))
        return np.stack(ps)
    out={}
    for arm in e132["arms"]:
        ages=[cfg["base_age"],cfg["final_age"]]
        v=[metrics(arm,a) for a in ages]
        labels=("accuracy","requested","wrong","margin")
        summary=lambda z:{k:stat(z[:,i,:]) for i,k in enumerate(labels)}
        metrics1024,metrics2048=map(summary,v)
        out[arm]={"base":metrics1024,"final":metrics2048,"change":summary(v[1]-v[0])}
    g=cfg["gates"]
    eligible={a: (min(v["final"]["accuracy"]["seeds"])>=g["minimum_exact_each_seed"] and
                  min(v["final"]["margin"]["seeds"])>=g["minimum_known_margin_each_seed"] and
                  v["final"]["margin"]["ci95"][0]>g["minimum_aggregate_lower_margin"]) for a,v in out.items()}
    return {"estimates":out,"per_arm_go":eligible,"go":all(eligible[a] for a in g["required_arms"]),
            "decision_scope":"known-code development only","held_code_scoring_calls":0}


def evaluate(paths,fac,cfg,e132,up,part):
    m=read_manifest(paths,fac,up)
    admitted=admit(paths,fac,cfg,e132,m)
    work=paths.work
    out=work/part
    base=work/"calibration"
    fac.require(not out.exists(),"Duplicate evaluation")
    man_sha=fac.digest(work/"manifest.json")
    if part=="assessment":
        pre=fac.read(base/"receipt.json")
        fac.require(pre["fit_receipts"]==admitted and pre["manifest_sha256"]==man_sha and
          pre["body_file_sha256"]==m["archives"]["calibration"]["sha256"] and pre["assessment_scored"] is False
          and pre["rival_sha256"]==fac.digest(base/"rivals.json") and
          pre["profile_sha256"]==fac.digest(base/"lag-means.json"),"Selection boundary mismatch")
        chosen=fac.read(base/"rivals.json")
        fac.require(chosen==select(fac,m,fac.read(base/"lag-means.json")),"Wrong frozen rival")
    else:
        fac.require(not (work/"assessment").exists(),"Assessment already visible")
    scored,oracle,timing=eval_bank(paths,fac,cfg,e132,up,m,part)
    with TemporaryDirectory(dir=work,prefix=f".{part}-") as temp:
        t=Path(temp)
        profiles={k:x.mean(1).tolist() for k,(x,_) in scored.items()}
        fac.write(t/"lag-means.json",profiles)
        payload={"timing":timing,"fit_receipts":admitted,"body_file_sha256":m["archives"][part]["sha256"],
                 "manifest_sha256":man_sha,"profile_sha256":fac.digest(t/"lag-means.json"),
                 "cue_blind_oracle":oracle,"scored_known_query_ids":m["known_lags"],
                 "new_held_queries_rendered":False}
        if part=="calibration":
            fac.write(t/"rivals.json",select(fac,m,profiles))
            payload.update({"rival_sha256":fac.digest(t/"rivals.json"),"assessment_scored":False})
        else:
            payload.update({"selection_sha256":fac.digest(base/"receipt.json"),"result":analyze(scored,chosen,fac,cfg,e132,m)})
            q=population_oracle()
            payload["population_cue_blind_oracle"]={"value":float(q),"numerator":q.numerator,"denominator":q.denominator}
        fac.write(t/"receipt.json",payload)
        t.rename(out)
    print("Sealed",part,flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","fit","wave","calibration","assessment"))
    for name in ("parent","prior","geometry","e132","work"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--arm")
    p.add_argument("--seed",type=int)
    p.add_argument("--run-log",type=Path)
    ns=p.parse_args()
    fac,cfg,e132=sources(ns)
    if ns.phase=="wave":
        wave(ns,fac,cfg,e132)
        return
    up=fac.upstream(ns.parent,ns.geometry)
    if ns.phase=="freeze":
        freeze(ns,fac,cfg,e132,up)
    elif ns.phase=="fit":
        fac.require((ns.seed,ns.arm) in keys(cfg,e132),"Wrong pilot fit")
        fit(ns,fac,cfg,e132,up,(ns.seed,ns.arm))
    else:
        evaluate(ns,fac,cfg,e132,up,ns.phase)


if __name__=="__main__":
    main()
