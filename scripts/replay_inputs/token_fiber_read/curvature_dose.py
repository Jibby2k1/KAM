"""Check finite scaling of the cache-pooling effect in actual token space."""
import argparse
from pathlib import Path

import numpy as np

from fiber_model import equal_groups, load, read, record_probs_np, sha, write

DOSES=(.125,.25,.5,1.,2.)


def run(parent,work,out):
    fit=read(work/"fit.json")
    assert sha(work/"fit.json")==read(work/"FIT_SEAL.json")["fit"]
    result={}
    for model, learned in fit["models"].items():
        totals={str(d):[] for d in DOSES}
        params=learned["arms"]["record/ordinary"]["parameters"]
        coeffs=[np.asarray(p["192"]) for p in params.values()]
        for name,row in fit["doc_registry"]["domains"].items():
            if row["role"]!="dev":
                continue
            folder=parent if row["folder"]=="parent" else parent/"replacement"
            bank=load(folder,model,name,row["tape"],row["genre"])
            valid=bank["w"]>0.
            groups=equal_groups(bank["labels"],valid)
            first=valid&~np.tril(groups,k=-1).any(2)
            for d in DOSES:
                for theta in coeffs:
                    a=record_probs_np(bank["record"],bank["w"],d*theta)
                    b=record_probs_np(bank["group"],bank["w"],d*theta)
                    diff=np.einsum("bij,bj->bi",groups,a-b)
                    totals[str(d)].append(.5*(np.abs(diff)*first).sum(1))
        tv={k:float(np.concatenate(v).mean()) for k,v in totals.items()}
        result[model]=dict(mean_total_variation=tv,quadratic_ratio={str(d):tv[str(d)]/(d*d)/tv["1.0"] for d in DOSES})
    write(out,dict(result=result,scope="opened development groups; identical scaled learned coefficients",fit=sha(work/"fit.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","work","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.parent,a.work,a.out)
