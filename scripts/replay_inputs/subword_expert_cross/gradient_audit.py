"""Qualify the local-expert reweighting law before interpreting held loss."""
import argparse
from pathlib import Path

import numpy as np

from cross import BASES, GATE, make, reference_checks
from occurrence import Counts, load, weights
from prepare import write


def audit(previous):
    count=Counts(load(previous,"count-train"))
    coeff=reference_checks(previous)
    result={}
    for role in ("fit","dev"):
        f=make(previous,role,count,coeff)
        elig=f["p"].any(axis=-1)
        allowed=GATE*elig
        ws=weights(f["offset"],f["p"])
        target=f["y"]
        C=f["fixed_hit"]
        core=ws*(target-C[:,None])
        denom={name:((1-allowed)*b+allowed*C) for name,b in f["base"].items()}
        slopes={name:-allowed[:,None]*core/P[:,None] for name,P in denom.items()}
        a,b=[slopes[k] for k in BASES]
        np.testing.assert_allclose(b,a*denom["counts"][:,None]/denom["decoder"][:,None],rtol=2e-15,atol=2e-15)
        unsupported=(target&f["p"]).any(axis=-1)==0
        np.testing.assert_array_equal(a[unsupported],np.zeros_like(a[unsupported]))
        np.testing.assert_array_equal(b[unsupported],np.zeros_like(b[unsupported]))
        rows=np.flatnonzero((np.abs(core)>0).any(axis=-1))[::101]
        probe=[]
        step=1e-5
        for i in rows:
            idx=int(np.argmax(np.abs(core[i])))
            for name,base in f["base"].items():
                s=f["offset"][i].copy()
                s[idx]+=step
                plus=(1-allowed[i])*base[i]+allowed[i]*np.dot(weights(s,f["p"][i]),target[i])
                s[idx]-=2*step
                minus=(1-allowed[i])*base[i]+allowed[i]*np.dot(weights(s,f["p"][i]),target[i])
                probe.append(abs((-np.log(plus)+np.log(minus))/(2*step)-slopes[name][i,idx]))
        max_error=max(probe)
        if max_error>1e-8:
            raise ValueError("finite differences contradict read derivative")
        aggregates={}
        for name,sg in slopes.items():
            norm=np.linalg.norm(sg,axis=1)
            aggregates[name]={"sum_row_norm":float(norm.sum()),
                               "share_ambiguous_norm":float(norm[f["ambiguity"]].sum()/norm.sum()),
                               "effective_targets":float(norm.sum()**2/(norm@norm)),
                               "feature_gradient":(f["x"].reshape(-1,3).T@sg.ravel()/len(sg)).tolist()}
        result[role]={"targets":len(target),"nonzero_gradient_rows":int((np.abs(core)>0).any(axis=1).sum()),
                      "finite_difference_checks":len(probe),"max_finite_difference_error":float(max_error),
                      "row_rescaled_global_cosine":float(np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),
                      "aggregates":aggregates}
    return {"common_cache_weight":GATE,"roles":result}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write(a.output,audit(a.prior))
