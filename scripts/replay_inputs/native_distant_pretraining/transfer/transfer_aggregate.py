"""Summarize identical publisher-disjoint rows with paired document uncertainty."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_score import draws,summary
from native_tape import sha,write
from qualify_fit import MODES,SEEDS,TOL


def read(p):
    return json.loads(p.read_text())


def run(source,results,qualified,out):
    seal=read(qualified)
    final={}
    for role in ("book","crec"):
        count=read(results/f"count-{role}.json")
        docs=sorted(count["groups"],key=int)
        assert len(docs)>=6 and count["tape"]==sha(source)
        base_count=np.array([count["groups"][k] for k in docs])
        matrices={}
        for mode in MODES:
            for seed in SEEDS:
                raw=read(results/f"{role}-{seed}-{mode}.json")
                assert raw["qualification"]==sha(qualified) and raw["tape"]==count["tape"]
                assert raw["fit"]==seal["fit"][f"fit-{seed}-{mode}.json"]
                data=raw["held"]
                assert data["max_sham"]<=TOL and data["max_restore"]<=TOL
                assert set(data["groups"])==set(docs)
                matrices.setdefault(mode,[]).append([data["groups"][d] for d in docs])
        matrices={k:np.asarray(v) for k,v in matrices.items()}
        den=matrices["short"][...,0]
        assert all(np.array_equal(den,x[...,0]) for x in matrices.values())
        assert np.array_equal(den[0,:,0],base_count[:,0])
        idx=draws(len(docs))
        comparisons={}
        for model,base in (("product","fixed"),("product","affine"),("fixed","local"),
                           ("product","wide"),("fixed","short"),("wide","short")):
            difference=matrices[base][...,1]-matrices[model][...,1]
            comparisons[f"{model}_over_{base}"]={s:summary(difference[:,:,i],den[:,:,i],idx)
                                                  for i,s in enumerate(data["strata"])}
        scores={k:summary(v[:,:,0,1],den[:,:,0],idx) for k,v in matrices.items()}
        by_count={k:summary(base_count[None,:,1]-v[:,:,0,1],den[:,:,0],idx) for k,v in matrices.items()}
        i=data["strata"].index("paired_edit")
        edits={mode:{m:summary(v[:,:,i,j],den[:,:,i],idx) for j,m in enumerate(data["metrics"])
                     if m in {"removed","sham","restored","dose","gate","far_weight"}} for mode,v in matrices.items()}
        final[role]=dict(targets=int(den[0,:,0].sum()),documents=len(docs),scores=scores,comparison=comparisons,
                         count=count["mean"],count_comparison=by_count,edit=edits,
                         decisions={k: v["all"]["mean"]>=.002 and v["all"]["doc_ci95"][0]>0
                                    and min(v["all"]["per_seed"])>0 for k,v in comparisons.items()
                                    if k in ("product_over_fixed","product_over_affine")})
    write(out,dict(results=final,source=sha(source),qualification=sha(qualified)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","results","qualified","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.source,a.results,a.qualified,a.output)
