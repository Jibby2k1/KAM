"""Fit pooled likelihood gates and freeze strengths on separate articles."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from guard import proposal
from held import snapshot
from native_tape import sha, write
from router import GRID, MODES, STATIC, endpoints, features, nll_objective, probabilities, weight
from signed import SEEDS, read
from verifier import load


def fit(record, prior, utility, output, seed):
    root = record/"features"
    prev = prior/"run"/"SEAL.json"
    seal = read(record/"run"/"SEAL.json")
    assert seal["prior"] == sha(prev)
    assert seal["features"]["dev"] == sha(root/"dev-features.json")
    original = utility/f"utility-{seed}.json"
    h = read(original)
    assert h["features"] == seal["features"]["dev"] and h["prior"] == sha(prev)
    old, free = [snapshot(prior, read(prev), seed, k) for k in ("preserve","free")]
    source = h["controllers"]
    train = [load(root,"dev",f"fit-{k}") for k in (0,1)]
    cal = [load(root,"dev",f"cal-{k}") for k in (0,1)]
    for a,b in (train,cal):
        np.testing.assert_array_equal(a["docs"],b["docs"])
    use = np.isin(train[0]["docs"],h["fit_docs"])
    assert set(cal[0]["docs"]) == set(h["calibration_docs"])
    assert not set(train[0]["docs"]).intersection(cal[0]["docs"])
    train = [{k:v[use] for k,v in d.items()} for d in train]
    train_p = [endpoints(d,old,free,source) for d in train]
    cal_p = [endpoints(d,old,free,source) for d in cal]
    p = np.concatenate([proposal(d,x[0],x[2],x[3]) for d,x in zip(train,train_p,strict=True)])
    u = np.concatenate([proposal(d,x[1],x[2],x[3]) for d,x in zip(train,train_p,strict=True)])
    delta = u-p

    def calibration(fn):
        return float(np.mean([(-np.log(probabilities(d,param,fn(d,param))["repair"])).mean()
                             for d,param in zip(cal,cal_p,strict=True)]))
    stat = [calibration(lambda d, p, a=a: np.full(len(d["p"]),a)) for a in STATIC]
    saved = {}
    for mode in MODES:
        cols = np.concatenate([features(d,z[0],z[1],z[4],mode) for d,z in zip(train,train_p,strict=True)])
        m = cols.mean(0)
        s = np.maximum(cols.std(0),1e-6)
        x = np.column_stack((np.ones(len(cols)),(cols-m)/s))
        zero = np.zeros(x.shape[1])
        trace = [nll_objective(zero,x,p,delta,len(x))[0]]
        opt = minimize(nll_objective,zero,args=(x,p,delta,len(x)),method="L-BFGS-B",jac=True,
              callback=lambda z: trace.append(nll_objective(z,x,p,delta,len(x))[0]),
              options=dict(maxiter=100,ftol=1e-12,gtol=1e-8))
        assert opt.success or np.abs(opt.jac).max() < 1e-6, opt.message
        info=dict(center=m.tolist(),scale=s.tolist(),theta=opt.x.tolist(),trace=trace)
        val = [calibration(lambda d,p,a=a: weight(d,p,mode,dict(info,strength=a))) for a in GRID]
        saved[mode] = dict(info,strength=GRID[int(np.argmin(val))],calibration=val)
    output.mkdir(mode=0o700,exist_ok=True)
    write(output/f"router-{seed}.json",dict(seed=seed,utility=sha(original),dev=seal["features"]["dev"],
          fixed_alpha=STATIC[int(np.argmin(stat))],fixed_cal=stat,models=saved,fit_targets=len(p)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("record","prior","utility","output"):
        p.add_argument(name,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    fit(a.record,a.prior,a.utility,a.output,a.seed)
