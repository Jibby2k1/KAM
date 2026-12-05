"""Freeze gate fits on OpenStax, then evaluate the fixed cohort of court opinions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp

from aggregate import SEEDS
from fit import array_hash,cache_probs,cache_view,features,get,held_counts,prior,summarize,train_rows,WIDTH
from mixture import switching
from model import INITIAL, evaluate, fit, gradient_audit

BASELINE_SHA = "311af8b77ef781732e9d6886fb9abd5c75df8ec7704c3efab6ac97e9b9026879"
PROTOCOL_SHA = "b459d69e75393cc86bcd1010b82d25fc696a3986167d9e2a936542196f8decbb"
DOMAINS = ("term23","term24")
FIT_ARMS=("constant","conditioned","recurrent")
CONTRASTS={"over_fixed":("fixed_bayes","conditioned"),"over_constant":("constant","conditioned"),
           "over_recurrent":("recurrent","conditioned"),"over_old_trace":("old_trace","conditioned"),
           "align_features":("feature_sham","conditioned"),"constant_over_fixed":("fixed_bayes","constant")}


def arrays(data, rows, anchor):
    tape = cache_view(data,4096)
    count = anchor["count"]
    base = np.exp(held_counts(rows,data["windows"],count["order"],count["alpha_idx"]))
    memory, mass, visible = cache_probs(tape, anchor["caches"]["count_long"])
    heavy = np.where(visible,.25*base + .75*memory,base)
    x = features(tape,base,memory,mass,visible,False).reshape(-1,WIDTH,4)
    changed = {**tape, "windows":tape["windows"].copy()}
    changed["windows"][:,1:] ^= 17
    m_edit,mass_edit,ok_edit=cache_probs(changed,anchor["caches"]["count_long"])
    np.testing.assert_array_equal(
        x.reshape(-1,4), features(changed,base,m_edit,mass_edit,ok_edit,False))
    return x, base.reshape(-1,WIDTH), heavy.reshape(-1,WIDTH), visible, (tape,memory,mass)


def verify_baseline(base_loss, x, base, heavy):
    losses,_,_ = evaluate(np.zeros(8),x,base,heavy,"conditioned")
    np.testing.assert_allclose(losses.ravel(),base_loss,atol=1e-12,rtol=0)


def fitted(old, original_seal, root, seed):
    if prior.stamp(root/"PROTOCOL.md")!=PROTOCOL_SHA or prior.stamp(original_seal)!=BASELINE_SHA:
        raise ValueError("fixed protocol or experts differ")
    config=json.loads(original_seal.read_text())
    for name in ("train","dev"):
        if prior.stamp(old/f"{name}.npz")!=config["previous_input_hashes"][name]:
            raise ValueError("OpenStax input hash differs")
    anchor=config["seeds"][str(seed)]
    rows=train_rows(get(old,"train")["windows"],seed)
    if array_hash(rows)!=anchor["train_sample"]:
        raise ValueError("count exposure changed")
    x,base,heavy,_,_=arrays(get(old,"dev"),rows,anchor)
    fixtures=gradient_audit()
    fixed,_=switching(base.ravel(),heavy.ravel(),.04,.10,2/7)
    verify_baseline(fixed,x,base,heavy)
    by_arm={}
    for arm in FIT_ARMS:
        used=x[...,:1] if arm=="constant" else x
        by_arm[arm]=fit(used,base,heavy,arm)
        values,_,_=evaluate(np.asarray(by_arm[arm]["parameters"]),used,base,heavy,arm)
        by_arm[arm]["dev_nll"]=float(values.mean())
    return {"protocol":PROTOCOL_SHA,"frozen_experts":BASELINE_SHA,
            "seed":seed,"entries":len(base)*WIDTH,"fits":by_arm,"gradient_audit":fixtures,
            "fixed_nll":float(fixed.mean())}


def likelihood_audit(loss,base,heavy,rate,destination):
    """Use an unnormalized two-state forward recursion as a scoring reference."""
    checks=[]
    for i in np.linspace(0,len(base)-1,17,dtype=int):
        log_mass=np.log([1-INITIAL,INITIAL])
        for t in range(WIDTH):
            if t:
                entry=rate[i,t]*destination[i,t]
                exit=rate[i,t]*(1-destination[i,t])
                transition=np.log([[1-entry,entry],[exit,1-exit]])
                log_mass=logsumexp(log_mass[:,None]+transition,axis=0)
            log_mass+=np.log([base[i,t],heavy[i,t]])
        checks.append(abs(loss[i].sum()+logsumexp(log_mass)))
    if max(checks)>1e-9:
        raise ValueError("independent held forward likelihood differs")
    return {"windows":len(checks),"max_error":float(max(checks))}


def stress(theta,x,base,heavy):
    _,low,(rate,dest)=evaluate(theta,x,base,heavy,"conditioned",initial=.01)
    _,high,_=evaluate(theta,x,base,heavy,"conditioned",initial=.99)
    a,b=rate*dest,rate*(1-dest)
    A,B=np.sqrt((1-a)*(1-b)),np.sqrt(a*b)
    rho=(A-B)/(A+B)
    gap=high-low
    excess=(gap[:,1:]-rho[:,1:]*gap[:,:-1]).max()
    if excess>1e-12 or gap.min() < -1e-12:
        raise ValueError("shared-expert contraction fails")
    return {"max_rho":float(rho.max()),"max_gap":gap.max(axis=0).tolist(),
            "median_gap":np.median(gap,axis=0).tolist(),"max_excess":float(excess),
            "mean_rate":float(rate[:,1:].mean()),"mean_destination":float(dest[:,1:].mean())}


def score(old, original_seal, root, seed):
    config=json.loads(original_seal.read_text())
    published=json.loads((root/"fit-seal.json").read_text())
    if published["protocol"]!=PROTOCOL_SHA or published["frozen_experts"]!=BASELINE_SHA:
        raise ValueError("fit seal does not match protocol")
    for item,sha in published["files"].items():
        if prior.stamp(root/item)!=sha:
            raise ValueError(f"sealed fitted data changed: {item}")
    if prior.stamp(original_seal)!=BASELINE_SHA or prior.stamp(old/"train.npz")!=config["previous_input_hashes"]["train"]:
        raise ValueError("frozen expert inputs changed")
    anchor=config["seeds"][str(seed)]
    train=train_rows(get(old,"train")["windows"],seed)
    if array_hash(train)!=anchor["train_sample"]:
        raise ValueError("count exposure changed")
    arms=json.loads((root/f"fit-{seed}.json").read_text())["fits"]
    sources=json.loads((root/"source-receipt.json").read_text())
    output={"seed":seed,"fit_seal":prior.stamp(root/"fit-seal.json"),"domains":{}}
    for domain in DOMAINS:
        path=root/f"{domain}.npz"
        if sources["terms"][domain]["tape_sha256"]!=prior.stamp(path):
            raise ValueError("held tape differs from cohort receipt")
        data=get(root,domain)
        x,base,heavy,visible,extras=arrays(data,train,anchor)
        tape,memory,mass=extras
        fixed,_=switching(base.ravel(),heavy.ravel(),.04,.10,2/7)
        trace=features(tape,base.ravel(),memory,mass,visible,True)
        gate=.75*expit(trace @ anchor["converged_gates"]["recurrent"]["coefficients"])*visible
        loss={"fixed_bayes":fixed,
              "old_trace":-np.log((1-gate)*base.ravel()+gate*memory)}
        for arm in FIT_ARMS:
            used=x[...,:1] if arm=="constant" else x
            theta=np.asarray(arms[arm]["parameters"])
            losses,states,scales=evaluate(theta,used,base,heavy,arm)
            loss[arm]=losses.ravel()
        dt=np.asarray(arms["conditioned"]["parameters"])
        shuffled=x.copy()
        offsets=1+(np.arange(len(x))*71)%(WIDTH-1)
        shuffled[...,1:]=x[np.arange(len(x))[:,None],(np.arange(WIDTH)+offsets[:,None])%WIDTH,1:]
        swapped,_,_=evaluate(dt,shuffled,base,heavy,"conditioned")
        loss["feature_sham"]=swapped.ravel()
        table=summarize(data,loss)
        record={"tallies":table,"stress":stress(dt,x,base,heavy),"tape_sha256":sources["terms"][domain]["tape_sha256"],
                "feature_profiles":{}}
        conditioned,states,(rate,dest)=evaluate(dt,x,base,heavy,"conditioned")
        record["forward_audit"]=likelihood_audit(conditioned,base,heavy,rate,dest)
        agree=x[...,3]
        for name,mask in (("low_agreement", (agree<.5)&visible.reshape(agree.shape)),
                          ("high_agreement",(agree>=.5)&visible.reshape(agree.shape))):
            record["feature_profiles"][name]={"bytes":int(mask.sum()),
                "rate":float(rate[mask].mean()),"destination":float(dest[mask].mean()),
                "trust":float(expit(states[mask]).mean()),"fixed_gain":float((fixed.reshape(mask.shape)-conditioned)[mask].mean())}
        output["domains"][domain]=record
    prior.write(root/f"held-{seed}.json",output)


def reduce(root):
    seeds=[json.loads((root/f"held-{seed}.json").read_text()) for seed in SEEDS]
    seal=prior.stamp(root/"fit-seal.json")
    if any(row["fit_seal"]!=seal for row in seeds):
        raise ValueError("held results were not from the sealed gate fits")
    report={"fit_seal":seal,"terms":{}}
    for domain in DOMAINS:
        rs=[r["domains"][domain] for r in seeds]
        if len({r["tape_sha256"] for r in rs})!=1:
            raise ValueError("held tapes differ between seeds")
        out={}
        for group in rs[0]["tallies"]:
            prepared=[r["tallies"][group] for r in rs]
            counts=np.array(prepared[0]["chapter_counts"])
            if any(not np.array_equal(counts,r["chapter_counts"]) for r in prepared):
                raise ValueError("held case counts differ between seeds")
            positive=counts>0
            counts=counts[positive]
            sums={k:np.asarray([r["sums"][k] for r in prepared])[:,positive] for k in prepared[0]["sums"]}
            draws=np.random.default_rng(98127).integers(0,len(counts),size=(4000,len(counts)))
            results={}
            for name,(ref,new) in CONTRASTS.items():
                delta=sums[ref]-sums[new]
                means=delta.mean(axis=0)
                boot=means[draws].sum(axis=1)/counts[draws].sum(axis=1)
                results[name]={"gain":float(means.sum()/counts.sum()),"ci95":np.quantile(boot,[.025,.975]).tolist(),
                               "seed_gains":(delta.sum(axis=1)/counts.sum()).tolist()}
            out[group]={"bytes":int(counts.sum()),"cases":len(counts),"contrasts":results,
                "nll":{k:float(v.mean(axis=0).sum()/counts.sum()) for k,v in sums.items()}}
        report["terms"][domain]=out
    def passes(row):
        return all(c["gain"]>=.005 and c["ci95"][0]>0 and min(c["seed_gains"])>0
                   for c in (row["over_fixed"],row["over_constant"]))
    report["advance"]=all(passes(r["all"]["contrasts"]) for r in report["terms"].values())
    prior.write(root/"summary.json",report)


def freeze(root):
    files={}
    for seed in SEEDS:
        path=root/f"fit-{seed}.json"
        row=json.loads(path.read_text())
        if row["seed"]!=seed or row["protocol"]!=PROTOCOL_SHA or row["frozen_experts"]!=BASELINE_SHA:
            raise ValueError("cannot freeze a mismatched fitted gate")
        files[path.name]=prior.stamp(path)
    files["source-receipt.json"]=prior.stamp(root/"source-receipt.json")
    files["PROTOCOL.md"]=prior.stamp(root/"PROTOCOL.md")
    prior.write(root/"fit-seal.json",{"protocol":PROTOCOL_SHA,"frozen_experts":BASELINE_SHA,"files":files})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","seal","score","summary"))
    p.add_argument("root",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("original_seal",type=Path)
    p.add_argument("--seed",choices=SEEDS,type=int)
    a=p.parse_args()
    if a.mode in ("fit","score") and a.seed is None:
        p.error("--seed is required for fitting or scoring")
    if a.mode=="fit":
        prior.write(a.root/f"fit-{a.seed}.json",fitted(a.old,a.original_seal,a.root,a.seed))
    elif a.mode=="seal":
        freeze(a.root)
    elif a.mode=="score":
        score(a.old,a.original_seal,a.root,a.seed)
    else:
        reduce(a.root)
