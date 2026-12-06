"""Post hoc arbitration between aligned continuations and generic smoothing."""
import argparse
from pathlib import Path

import numpy as np

from cross import BASES, DOMAINS, GATE, combine, make, reference_checks, rotated
from occurrence import Counts, load, weights
from prepare import write


def panelfit(m,changes,groups):
    ids=np.unique(groups[m],return_inverse=True)[1]
    n=np.bincount(ids)
    total=np.bincount(ids,weights=changes[m])
    draws=np.random.default_rng(165119).integers(0,len(n),size=(5000,len(n)))
    distribution=total[draws].sum(axis=1)/n[draws].sum(axis=1)
    return {"tokens":int(n.sum()),"chapters":len(n),"difference":float(total.sum()/n.sum()),
            "ci95":np.quantile(distribution,[.025,.975]).tolist()}


def run(root,prior):
    coefficients=reference_checks(prior)
    count=Counts(load(prior,"count-train"))
    results={}
    for name in DOMAINS:
        f=make(root,name,count,coefficients)
        d=load(root,name)
        o,p,g=f["offset"],f["p"],f["group"]
        allowed=p.any(-1)
        W=weights(o,p)
        values=d["value"].copy()
        for i in np.flatnonzero((f["age"]>128).sum(axis=-1)>1):
            for depth in range(1,5):
                j=np.flatnonzero((f["age"][i]>128)&(f["depth"][i]==depth))
                if len(j)>1:
                    values[i,j]=np.roll(values[i,j],1+i%(len(j)-1))
        shifted=(W*(values==f["target"][:,None])).sum(-1)
        shuffled,_=rotated(f)
        modified=f["x"].copy()
        modified[...,2]=(f["q"][:,None]*shuffled).sum(-1)
        clause=(weights(modified@coefficients,p)*f["y"]).sum(-1)
        calibration=count.mass[f["target"]]
        result={}
        for label,b in f["base"].items():
            control=combine(b,f["fixed_hit"],allowed)
            plain=-np.log(b)
            mask={"all":np.ones_like(allowed),"ambiguous":f["ambiguity"]}
            arrays={"fixed_gain":plain-control,
                    "far_value_rotation_cost":combine(b,shifted,allowed)-control,
                    "clause_rotation_cost":combine(b,clause,allowed)-control,
                    "marginal_mixture_gain":plain-combine(b,calibration,allowed)}
            result[label]={key:{sub:panelfit(m,v,g) for sub,m in mask.items()}
                           for key,v in arrays.items()}
        results[name]=result
    return {"design":"post hoc frozen read diagnostics; weights, gate, and local predictor remain fixed",
            "common_weight":GATE,"domains":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    a=p.parse_args()
    write(a.root/"fixed-diagnostics.json",run(a.root,a.prior))
