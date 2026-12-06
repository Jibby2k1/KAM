"""Optimize matched relative reads and pin their shared scalar cache dose."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from prepare import sha_file
from readout import ARMS,MASSES,SEEDS,features,load,objective,prob,read,start,weights,write


def calibrate(root):
    a=load(root,"validation")
    w=weights(a,start(a))
    nll=[float(-np.log(prob(a,w,alpha)).mean()) for alpha in MASSES]
    dose=MASSES[int(np.argmin(nll))]
    path=root/"run"/"MASS.json"
    path.parent.mkdir(mode=0o700,exist_ok=True)
    assert not path.exists()
    write(path,dict(selected=dose,diagnostic=dose==0,mass_for_fit=dose or .05,
          validation=sha_file(root/"features"/"validation.json"),choices=MASSES,nll=nll))


def fit(root,seed):
    r=root/"run"/"MASS.json"
    dose=read(r)
    assert dose["validation"]==sha_file(root/"features"/"validation.json")
    raw=load(root,"train")
    d=np.unique(raw["docs"])
    cal=np.unique(load(root,"validation")["docs"])
    assert not np.intersect1d(d,cal).size
    use=np.random.default_rng(seed).choice(d,size=(len(d)*3)//4,replace=False)
    selected=np.isin(raw["docs"],use)
    train={k:x[selected] for k,x in raw.items()}
    alpha=dose["mass_for_fit"]
    scores={}
    for mode in ARMS:
        x=features(train,mode)
        zero=np.zeros(x.shape[-1])
        trace=[objective(zero,train,x,alpha)[0]]
        f=lambda w: objective(w,train,x,alpha)
        opt=minimize(f,zero,method="L-BFGS-B",jac=True,callback=lambda w:trace.append(f(w)[0]),
                     options=dict(maxiter=100,ftol=1e-13,gtol=1e-9))
        assert opt.success or np.abs(opt.jac).max()<1e-7, opt.message
        assert opt.fun<=trace[0]+1e-10
        scores[mode]=dict(coef=opt.x.tolist(),trace=trace,grad_max=float(np.abs(opt.jac).max()))
    write(root/"run"/f"fit-{seed}.json",dict(seed=seed,train_hosts=len(use),targets=int(selected.sum()),
          fit_stamp=sha_file(root/"features"/"train.json"),mass=sha_file(r),arms=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("mass","fit"))
    p.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.mode=="mass":
        calibrate(a.root)
    else:
        fit(a.root,a.seed)
