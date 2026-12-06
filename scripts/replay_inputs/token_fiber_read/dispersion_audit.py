"""Quantify the exact log-moment difference between the pooling orders."""
import argparse
from pathlib import Path

import numpy as np

from fiber_model import equal_groups, load, read, record_probs_np, sha, write


def geometry(data, arms):
    variables={}
    age_names=arms["record/ordinary"]["dev"]
    for age in sorted(age_names,key=int):
        fitted=arms["record/ordinary"]["parameters"]
        for seed,param in fitted.items():
            theta=np.asarray(param[age])
            moment=[]
            difference=[]
            for row in data.values():
                valid=row["w"]>0
                groups=equal_groups(row["labels"],valid)
                first=valid&~np.tril(groups,k=-1).any(2)
                use=first&(groups.sum(2)>1)
                norm=np.einsum("bij,bj->bi",groups,row["w"])
                conditional=np.divide(row["w"][:,None,:]*groups,norm[:,:,None],
                                      out=np.zeros_like(groups,dtype=float),where=norm[:,:,None]>0)
                scores=row["record"]@theta
                means=row["group"]@theta
                residual=scores[:,None,:]-means[:,:,None]
                j=np.log((conditional[use]*np.exp(residual[use])).sum(1))
                v=(conditional[use]*residual[use]**2).sum(1)/2.
                moment.append(np.stack([j,v],axis=1))
                assert np.all(j>=-2e-15)
                a=record_probs_np(row["record"],row["w"],theta)
                b=record_probs_np(row["group"],row["w"],theta)
                diff=np.einsum("bij,bj->bi",groups,a-b)
                difference.append(.5*(np.abs(diff)*first).sum(1))
            pair=np.concatenate(moment)
            tv=np.concatenate(difference)
            variables[f"{age}/{seed}"]=dict(
                mean_log_moment=float(pair[:,0].mean()),
                mean_half_variance=float(pair[:,1].mean()),
                mean_absolute_taylor_error=float(np.abs(pair[:,0]-pair[:,1]).mean()),
                tail_log_moment=float(np.quantile(pair[:,0],.95)),
                mean_token_total_variation=float(tv.mean()),
                duplicate_groups=len(pair), tokens=len(tv),
            )
    return variables


def run(parent,work,out):
    fit=read(work/"fit.json")
    assert sha(work/"fit.json")==read(work/"FIT_SEAL.json")["fit"]
    models={}
    for model,rec in fit["models"].items():
        data={}
        for name,row in fit["doc_registry"]["domains"].items():
            if row["role"]=="dev":
                path=parent if row["folder"]=="parent" else parent/"replacement"
                data[name]=load(path,model,name,row["tape"],row["genre"])
        models[model]=geometry(data,rec["arms"])
    write(out,dict(fit=sha(work/"fit.json"),scope="opened dev only; same record-ordinary coefficient on both pooling orders",models=models))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","work","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.parent,a.work,a.out)
