"""Seal one feature gate and matched controls, then evaluate on held sources."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize,minimize_scalar
from scipy.special import expit

from aggregate import paired
from train import sha,write

CAP=.25
RIDGES=(.001,.01,.1)
PANELS=("fomc","bronte","wells")
FEATURES={
    "learned":tuple(range(8)),
    "support_only":(2,3,4,5),
    "entropy_only":(0,1),
}
BASELINES=("zero","fixed","constant","support_only","entropy_only","proxy","oracle")
STRATA=("all","support","joint","wrong")


def read(root,stage,name,seal=None):
    receipt_path=root/f"{stage}-capture.json"
    r=json.loads(receipt_path.read_text())
    x=root/f"captured-{name}.npz"
    if (r["lock"]!=sha(root/"lock.json") or r["code"]!=sha(Path(__file__).with_name("capture_adaptive.py"))
            or sha(x)!=r["domains"][name]["sha256"] or r["fit_seal"]!=seal):
        raise ValueError("captured arrays changed or seal does not match")
    with np.load(x) as f:
        data=dict(f)
    if len(data["hard"])!=r["domains"][name]["targets"] or not np.isfinite(data["features"]).all():
        raise ValueError("changed denominators or nonfinite features")
    data["ratio"]=data["independent"]/data["hard"]-1.
    np.testing.assert_array_equal(data["ratio"][~data["support"]],0.)
    return data


def gain(ratio,alpha):
    return np.log1p(alpha*ratio)


def fit_gate(z,ratio,support,penalty):
    def loss(beta):
        p=expit(z@beta)
        gate=CAP*p*support
        obj=-gain(ratio,gate).mean()+.5*penalty*np.dot(beta[1:],beta[1:])
        d=-(ratio/(1+gate*ratio))*gate*(1-p)
        grad=z.T@d/len(ratio)
        grad[1:]+=penalty*beta[1:]
        return obj,grad
    x=np.zeros(z.shape[1])
    x[0]=np.log(1/7)
    result=minimize(loss,x,jac=True,method="L-BFGS-B",bounds=[(-18,18)]+[(-8,8)]*(len(x)-1),
                    options={"maxiter":300,"ftol":1e-14,"gtol":1e-9})
    if not result.success:
        raise ValueError(f"gate fit did not converge: {result.message}")
    return result.x,{"n_iter":int(result.nit),"gradient_max":float(np.abs(result.jac).max())}


def design(x,center,scale,columns):
    return np.column_stack((np.ones(len(x)), (x[:,columns]-center)/scale))


def fit(root):
    data=read(root,"dev","dev")
    groups=data["groups"]
    a=np.char.startswith(groups,"economics:")
    b=np.char.startswith(groups,"philosophy:")
    if (a&b).any() or not (a|b).all() or len(np.unique(groups[a]))!=34 or len(np.unique(groups[b]))!=12:
        raise ValueError("unexpected development source partition")
    ratio=data["ratio"]
    r=ratio[b]
    best=minimize_scalar(lambda f:-gain(r,f).mean(),bounds=(0.,CAP),method="bounded",options={"xatol":1e-13})
    if not best.success:
        raise ValueError("fixed comparison failed")
    constant=min((0.,float(best.x),CAP),key=lambda f:-gain(r,f).mean())
    state={}
    for name,columns in FEATURES.items():
        cols=np.asarray(columns)
        x=data["features"][a&data["support"]][:,cols]
        center=x.mean(0)
        scale=np.maximum(x.std(0),1e-8)
        z=design(data["features"],center,scale,cols)
        candidates=[]
        for penalty in RIDGES:
            coefficients,status=fit_gate(z[a],ratio[a],data["support"][a],penalty)
            alpha=CAP*expit(z[b]@coefficients)*data["support"][b]
            candidates.append({"ridge":penalty,"coefficients":coefficients.tolist(),
                               "dev_gain":float(gain(r,alpha).mean()),"status":status})
        winner=max(candidates,key=lambda c:(c["dev_gain"],c["ridge"]))
        state[name]={"columns":list(columns),"center":center.tolist(),"scale":scale.tolist(),
                     "winner":winner,"trials":candidates}
    slope=data["features"][a&data["support"],6]
    cuts=np.unique(np.quantile(slope,np.arange(1,10)/10))
    seal={"lock":sha(root/"lock.json"),"dev_receipt":sha(root/"dev-capture.json"),
          "fitter":sha(Path(__file__)),"fit_targets":int(a.sum()),"dev_targets":int(b.sum()),
          "constant":constant,"constant_dev_gain":float(gain(r,constant).mean()),"cap":CAP,
          "fixed":1/32,"states":state,"log_slope_edges":cuts.tolist()}
    write(root/"fit-seal.json",seal)


def evaluate_policy(data,seal):
    support=data["support"]
    arr={"zero":np.zeros(len(support)),"fixed":support*seal["fixed"],"constant":support*seal["constant"],
         "proxy":data["teacher"],"oracle":CAP*(data["ratio"]>0)}
    for name,c in seal["states"].items():
        x=design(data["features"],c["center"],c["scale"],c["columns"])
        arr[name]=CAP*expit(x@c["winner"]["coefficients"])*support
    if any((alpha[~support]!=0).any() or (alpha<0).any() or (alpha>CAP+1e-10).any() for alpha in arr.values()):
        raise ValueError("policy violates the support or dose bound")
    return arr


def panel(data,values,k):
    mask=np.ones(len(values),bool) if k=="all" else data[k]
    groups,inv=np.unique(data["groups"][mask],return_inverse=True)
    return np.bincount(inv),np.bincount(inv,weights=values[mask],minlength=len(groups))[None,:]


def summarize(sources,seal):
    entries=[(arr,evaluate_policy(arr,seal)) for arr in sources]
    contrasts={}
    for new in ("learned","proxy","support_only","entropy_only","fixed","constant","oracle"):
        refs=("zero","constant","support_only") if new in ("proxy","learned") else ("zero",)
        for ref in refs:
            contrasts[f"{new}_over_{ref}"]={k:paired([
                panel(data,gain(data["ratio"],p[new])-gain(data["ratio"],p[ref]),k)
                for data,p in entries]) for k in STRATA}
    nlls={}
    for name in ("learned",*BASELINES):
        nlls[name]=float(-np.concatenate([np.log(d["hard"])+gain(d["ratio"],p[name]) for d,p in entries]).mean())
    for name in ("plain","fresh","independent"):
        nlls[name]=float(-np.concatenate([np.log(d[name]) for d,p in entries]).mean())
    routing={}
    for name in ("learned","proxy","support_only","entropy_only","constant"):
        all_=np.concatenate([p[name] for d,p in entries])
        eligible=np.concatenate([p[name][d["support"]] for d,p in entries])
        routing[name]={"mean":float(all_.mean()),"eligible_positive":float((eligible>0).mean()),
                       "eligible_quantiles":np.quantile(eligible,[.1,.5,.9]).tolist()}
    x=np.concatenate([d["features"][d["support"],6] for d,p in entries])
    y=np.concatenate([gain(d["ratio"][d["support"]],1/32) for d,p in entries])
    bins=np.searchsorted(seal["log_slope_edges"],x,side="right")
    calibration={}
    for b in range(len(seal["log_slope_edges"])+1):
        u=bins==b
        if u.any():
            calibration[str(b)]={"targets":int(u.sum()),"mean_signed_log_slope":float(x[u].mean()),
                                 "realized_fixed_gain":float(y[u].mean())}
    return {"contrasts":contrasts,"nll":nlls,"perplexity":{n:float(np.exp(v)) for n,v in nlls.items()},
            "routing":routing,"calibration":calibration}


def branch(value,mask):
    return {k:v[mask] for k,v in value.items()}


def score(root):
    seal_path=root/"fit-seal.json"
    seal=json.loads(seal_path.read_text())
    if seal["dev_receipt"]!=sha(root/"dev-capture.json") or seal["fitter"]!=sha(Path(__file__)):
        raise ValueError("frozen dosemaker changed")
    dev=read(root,"dev","dev")
    held={name:read(root,"held",name,sha(seal_path)) for name in PANELS}
    d={name:summarize([a],seal) for name,a in held.items()}
    d["books"]=summarize([held["bronte"],held["wells"]],seal)
    for role in ("economics","philosophy"):
        d[role]=summarize([branch(dev,np.char.startswith(dev["groups"],role+":"))],seal)
    outcomes={}
    for mode in ("learned","proxy"):
        outcomes[mode]={}
        for cohort in ("fomc","books"):
            q=d[cohort]["contrasts"]
            outcomes[mode][cohort]={
                k:q[f"{mode}_over_{k}"]["all"]["gain"]>=.0005 and q[f"{mode}_over_{k}"]["all"]["ci95"][0]>0
                for k in ("constant","support_only")}
            outcomes[mode][cohort]["zero"]=q[f"{mode}_over_zero"]["all"]["gain"]>0
    decision={k:all(all(c.values()) for c in panels.values()) for k,panels in outcomes.items()}
    write(root/"summary.json",{"panels":d,"decisions":decision,"checks":outcomes,
                              "seal":sha(seal_path),"held_receipt":sha(root/"held-capture.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","score"))
    p.add_argument("root",type=Path)
    a=p.parse_args()
    (fit if a.mode=="fit" else score)(a.root)
