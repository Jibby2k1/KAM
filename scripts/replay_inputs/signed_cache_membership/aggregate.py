"""Compute document-paired confidence intervals and the fixed-cap decisions."""
import argparse
from pathlib import Path

import numpy as np

from native_tape import sha,write
from signed import CAPS,MODES,SEEDS,key,read


def paired(x,n,indices):
    assert np.array_equal(n[0],n[1]) and np.array_equal(n[1],n[2])
    d=n[0]
    if not d.sum():
        return None
    m=x.sum()/n.sum()
    dn=d[indices].sum(1)
    mask=dn>0
    ss=x[:,indices[mask]].sum(2)/dn[mask]
    return dict(mean=float(m),per_seed=(x.sum(1)/d.sum()).tolist(),
                doc_ci=np.quantile(ss.mean(0),[.025,.975]).tolist(),
                targets=int(d.sum()),documents=int(np.count_nonzero(d)))


def agg(out,path):
    sealed=out/"SEAL.json"
    q=read(sealed)
    names={}
    for seed in SEEDS:
        row=read(out/f"held-{seed}.json")
        assert row["seal"]==sha(sealed) and row["seed"]==seed
        assert q["fit"][f"fit-{seed}.json"]==row["fit"]==sha(out/f"fit-{seed}.json")
        for role,r in row["result"].items():
            names.setdefault(role,[]).append(r)
    results={}
    for role,run in sorted(names.items()):
        columns=row["cols"];strata=row["strata"]
        docs=run[0]["base"]["docs"]
        indices=np.random.default_rng(111445).integers(len(docs),size=(20000,len(docs)))
        arrays={}
        for mode in run[0]:
            assert all(r[mode]["docs"]==docs for r in run)
            arrays[mode]=np.array([r[mode]["groups"] for r in run])
        n=arrays["base"][...,0]
        assert all(np.array_equal(x[...,0],n) for x in arrays.values())
        def summaries(matrix,metrics,subset=None):
            return {metric:{name:paired(matrix[:,:,i,columns.index(metric)],n[:,:,i],indices)
                            for i,name in enumerate(strata) if subset is None or name in subset}
                    for metric in metrics}
        comparisons={}
        rules=[(f"{m}/{key(b)}","preserve") for m in MODES for b in CAPS]
        rules.extend([(f"affine/{key(b)}",f"isotonic/{key(b)}") for b in CAPS])
        rules.extend([("prior_free","base"),("positive","preserve"),("affine/0.15","positive"),
                      ("product/0.15","affine/0.15"),("affine/uncapped","affine/0.15")])
        for p,ref in rules:
            diff=arrays[ref]-arrays[p]
            comparisons[p+"_over_"+ref]=summaries(diff,("nll","membership_nll","brier"),
                                                    ("all","hit","active_miss","far_only","deep"))
        retained={}
        for mode in run[0]:
            a=arrays[mode]
            retained[mode]=dict(nll=summaries(a,("nll","membership_nll","conditional_nll","mass","observed","brier"),
                                             ("all","hit","active_miss")),
                worst_miss=max(r[mode]["worst_miss"] for r in run),
                bins={k:np.array([r[mode]["bins"][k] for r in run]).sum(0).tolist() for k in ("n","prob","hit")})
        edit=summaries(arrays["preserve"],("cut","sham","restored"),("paired_edit",))
        choices={}
        for comparator in ("preserve","isotonic/0.15"):
            c=comparisons["affine/0.15_over_"+comparator]["nll"]["all"]
            choices[comparator]=c["mean"]>=.002 and c["doc_ci"][0]>0 and min(c["per_seed"])>0
        results[role]=dict(comparisons=comparisons,scores=retained,edits=edit,decisions=choices,
                           targets=int(n[0,:,0].sum()),documents=len(docs))
    write(path,dict(qualified=sha(sealed),panels=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    agg(a.run,a.out)
