"""Audit convergence with an independent optimizer on sealed development inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from fit import (GATE_CAP, cache_probs, cache_view, features, get, held_counts,
                 mixture, train_rows)


def new_fit(x,b,m,theta):
    def objective(w):
        s=expit(x@w)
        p=b+GATE_CAP*s*(m-b)
        gradient=x.T@(GATE_CAP*(b-m)/p*s*(1-s))/len(b)+2e-4*w
        return -np.log(p).mean()+1e-4*(w@w),gradient
    start=np.array(theta)
    a=objective(start)
    w=np.random.default_rng(357).normal(size=len(start))
    w/=np.linalg.norm(w)
    eps=1e-4
    difference=(objective(start+eps*w)[0]-objective(start-eps*w)[0])/(2*eps)
    np.testing.assert_allclose(difference,a[1]@w,atol=1e-8)
    result=minimize(objective,start,jac=True,method="SLSQP",bounds=[(-8,8)]*len(start),
                    options={"ftol":1e-13,"maxiter":100})
    return result.x,{"converged":bool(result.success),
                     "fit_gradient_max":float(np.max(np.abs(a[1]))),
                     "independent_loss_shift":float(result.fun-a[0]),
                     "independent_coefficient_shift_max":float(np.max(np.abs(result.x-start)))}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    train=get(a.root,"train")
    dev=get(a.root,"dev")
    all_result={}
    chapters={}
    for seed in (881431,881449,881461):
        rows=train_rows(train["windows"],seed)
        seal=json.loads((a.root/f"seed-{seed}/seal.json").read_text())
        co=seal["count"]
        params=seal["fits"]["count_long"]["parameters"]
        base=np.exp(held_counts(rows,dev["windows"],co["order"],co["alpha_idx"]))
        cache=cache_view(dev,4096)
        mem,mass,ok=cache_probs(cache,params)
        fits={}
        for arm in ("stateless","recurrent"):
            x=features(cache,base,mem,mass,ok,arm=="recurrent")
            coefficients=seal["fits"][arm]["coefficients"]
            w,detail=new_fit(x[ok],base[ok],mem[ok],coefficients)
            fits[arm]={"theta":w,"audit":detail}
        held={}
        for book in ("test_government","test_history"):
            data=get(a.root,book)
            b=np.exp(held_counts(rows,data["windows"],co["order"],co["alpha_idx"]))
            cache=cache_view(data,4096)
            m,mass,visible=cache_probs(cache,params)
            preds={}
            for arm,fit in fits.items():
                x=features(cache,b,m,mass,visible,arm=="recurrent")
                preds[arm]=mixture(b,m,GATE_CAP*expit(x@fit["theta"]),visible)
            x=features(cache,b,m,mass,visible,True,True)
            reset=mixture(b,m,GATE_CAP*expit(x@fits["recurrent"]["theta"]),visible)
            ids=np.repeat(data["chapter"],128)
            _,which=np.unique(ids,return_inverse=True)
            n=np.bincount(which)
            dif=preds["stateless"]-preds["recurrent"]
            held[book]=float(dif.mean())
            entry=chapters.setdefault(book,{"n":n,"stateless":[],"reset":[]})
            entry["stateless"].append(np.bincount(which,weights=dif))
            entry["reset"].append(np.bincount(which,weights=reset-preds["recurrent"]))
        all_result[str(seed)]={"fit_audit":{k:r["audit"] for k,r in fits.items()},
                               "refit_recurrent_gain":held}
    for book,entry in chapters.items():
        n=entry["n"]
        index=np.random.default_rng(11804).integers(0,len(n),size=(4000,len(n)))
        total=n[index].sum(axis=1)
        report={}
        for mode,description in (("stateless","recurrent_over_stateless"),("reset","state_ablation")):
            difference=np.array(entry[mode]).mean(axis=0)
            sampled=difference[index].sum(axis=1)/total
            report[description]={"gain":float(difference.sum()/n.sum()),
                                 "ci95":np.quantile(sampled,[.025,.975]).tolist()}
        all_result.setdefault("paired_refit",{})[book]=report
    a.output.write_text(json.dumps(all_result,indent=2,sort_keys=True)+"\n")
