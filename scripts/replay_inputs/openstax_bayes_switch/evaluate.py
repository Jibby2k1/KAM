"""Evaluate sealed predictors on whole new OpenStax books without fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from fit import (GATE_CAP,WIDTH,array_hash,cache_probs,cache_view,features,get,
                 held_counts,mixture,prior,summarize,train_rows)
from mixture import fixture,log_forward,switching

DOMAINS=("philosophy","economics","writing")


def heavy(base,memory,ok,amount):
    return np.where(ok,(1-amount)*base+amount*memory,base)


def evaluate(fresh,previous,seal,seed,domain):
    anchors=json.loads(seal.read_text())
    parameters=anchors["seeds"][str(seed)]
    source=previous/"train.npz"
    if prior.stamp(source)!=anchors["previous_input_hashes"]["train"]:
        raise ValueError("previous training inputs changed")
    windows=train_rows(get(previous,"train")["windows"],seed)
    if array_hash(windows)!=parameters["train_sample"]:
        raise ValueError("target exposures changed")
    data=get(fresh,domain)
    order=parameters["count"]["order"]
    index=parameters["count"]["alpha_idx"]
    base=np.exp(held_counts(windows,data["windows"],order,index))
    long=cache_view(data,4096)
    short=cache_view(data,128)
    lp=parameters["caches"]["count_long"]
    sp=parameters["caches"]["count_short"]
    memory,mass,ok=cache_probs(long,lp)
    compact,_,vis=cache_probs(short,sp)
    nll={
        "count":-np.log(base),
        "count_long":mixture(base,memory,lp[-1],ok),
        "count_short":mixture(base,compact,sp[-1],vis),
    }
    for gate in ("stateless","recurrent"):
        x=features(long,base,memory,mass,ok,gate=="recurrent")
        theta=parameters["converged_gates"][gate]["coefficients"]
        nll[gate]=mixture(base,memory,GATE_CAP*expit(x@theta),ok)
    s=anchors["switch"]
    high=heavy(base,memory,ok,s["heavy_cache_weight"])
    nll["bayes"],belief=switching(base,high,s["p01"],s["p10"],s["initial"])
    nll["static_prior"]=-np.log((1-s["initial"])*base+s["initial"]*high)
    nll["no_switch"],_=switching(base,high,0.,0.,s["initial"])
    alternate,_,ok_sham=cache_probs(cache_view(data,4096,True),lp)
    shuffled=heavy(base,alternate,ok_sham,s["heavy_cache_weight"])
    nll["far_sham"],_=switching(base,shuffled,s["p01"],s["p10"],s["initial"])
    check=[]
    for i in np.linspace(0,len(data["windows"])-1,num=17,dtype=int):
        take=slice(i*WIDTH,(i+1)*WIDTH)
        v=log_forward(base[take],high[take],s["p01"],s["p10"],s["initial"])
        check.append(abs(nll["bayes"][take].sum()-v))
    if max(check)>1e-8 or np.min(belief)<s["p01"]-1e-12 or np.max(belief)>1-s["p10"]+1e-12:
        raise ValueError("posterior calculation disagrees with its reference")
    has_cache=ok.reshape(-1,WIDTH).sum(axis=1)>=25
    pick=int(np.flatnonzero(has_cache)[0])
    take=slice(pick*WIDTH,(pick+1)*WIDTH)
    short_trace={"window_rank":pick,"cache_weight":(s["heavy_cache_weight"]*belief[take]).tolist(),
                 "static_cache_weight":s["heavy_cache_weight"]*s["initial"],
                 "heavy_minus_local_realized_log_ratio":np.log(high[take]/base[take]).tolist()}
    return {
        "tape_sha256":prior.stamp(fresh/f"{domain}.npz"),
        "log_forward_verified_windows":len(check),"max_window_likelihood_difference":max(check),
        "tallies":summarize(data,nll),"trace":short_trace,
        "effective_cache_weight_when_available":float(s["heavy_cache_weight"]*belief[ok].mean()),
    }


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh",type=Path);p.add_argument("previous",type=Path);p.add_argument("seal",type=Path)
    p.add_argument("seed",type=int);p.add_argument("output",type=Path)
    a=p.parse_args()
    fixture()
    if not a.seal.is_file():
        raise ValueError("freeze all gates before held decoding")
    output={"seed":a.seed,"fit_seal_hash":prior.stamp(a.seal),"domains":{}}
    for domain in DOMAINS:
        output["domains"][domain]=evaluate(a.fresh,a.previous,a.seal,a.seed,domain)
    prior.write(a.output,output)
