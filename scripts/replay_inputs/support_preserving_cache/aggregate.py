"""Replay paired source-cluster inference and the registered decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_tape import sha,write
from seal_strong import REGIMES, SEEDS


def read(p):
    return json.loads(p.read_text())


def summary(x,n,indices,seed_draw):
    assert x.shape==n.shape
    assert np.array_equal(n[0],n[1]) and np.array_equal(n[1],n[2])
    if n.sum()==0:
        return None
    sampled_n=n[0][indices].sum(1)
    ok=sampled_n>0
    assert np.any(ok)
    draws=x[:,indices[ok]].sum(2)/sampled_n[ok]
    return dict(targets=int(n[0].sum()),documents=int(np.count_nonzero(n[0])),
        mean=float(x.sum()/n.sum()),per_seed=(x.sum(1)/n.sum(1)).tolist(),
        document_ci=np.quantile(draws.mean(0),[.025,.975]).tolist(),
        paired_seed_document_ci=np.quantile(np.take_along_axis(draws.T,seed_draw[ok],1).mean(1),[.025,.975]).tolist())


def aggregate(root,out):
    qual=root/"SEAL.json"
    receipt=read(qual)
    all_results={}
    fit_out={}
    for regime in REGIMES:
        fit_out[regime]=[]
        all_results[regime]=[]
        for seed in SEEDS:
            fit=root/f"fit-{regime}-{seed}.json"
            assert sha(fit)==receipt["fit"][fit.name]
            fit_out[regime].append(read(fit))
            held=read(root/f"held-{regime}-{seed}.json")
            assert held["seal"]==sha(qual) and held["source"]==receipt["held_features"]
            assert held["regime"]==regime and held["seed"]==seed
            all_results[regime].append(held["result"])
    output={}
    for role in ("book","crec"):
        panel={}
        docs=sorted(all_results["free"][0][role]["base"]["groups"],key=int)
        rng=np.random.default_rng(652117)
        ident=rng.integers(len(docs),size=(20000,len(docs)))
        seed_draw=rng.integers(len(SEEDS),size=(20000,len(SEEDS)))
        arrays={}
        for regime,rs in all_results.items():
            for entry in rs:
                for mode,info in entry[role].items():
                    assert sorted(info["groups"],key=int)==docs
                    assert info["max_sham"]<=1e-12 and info["max_restore"]<=1e-12
                    if regime=="preserve":
                        assert info["max_miss_difference"]==0.
                    strata,metrics=info["strata"],info["metrics"]
                    arrays.setdefault(f"{regime}/{mode}",[]).append([info["groups"][d] for d in docs])
        arrays={k:np.asarray(v) for k,v in arrays.items()}
        n=arrays["free/base"][:,:,:,0]
        assert all(np.array_equal(v[:,:,:,0],n) for v in arrays.values())
        assert np.array_equal(arrays["free/base"][:,:,:,1],arrays["preserve/base"][:,:,:,1])

        def by_stratum(a):
            return {s:summary(a[:,:,i],n[:,:,i],ident,seed_draw) for i,s in enumerate(strata)}

        scores={k:by_stratum(v[:,:,:,1]) for k,v in arrays.items()}
        paired={}
        for regime in REGIMES:
            for selected,base in (("scalar","base"),("affine_rank","base"),("affine_rank","scalar"),
                                  ("affine_rank","affine"),("product_rank","affine_rank"),("product","affine")):
                a=arrays[f"{regime}/{base}"][:,:,:,1]-arrays[f"{regime}/{selected}"][:,:,:,1]
                paired[f"{regime}:{selected}_over_{base}"]=by_stratum(a)
        paired["preserve_over_free"]=by_stratum(
                arrays["free/affine_rank"][:,:,:,1]-arrays["preserve/affine_rank"][:,:,:,1])
        effects={}
        for regime in REGIMES:
            for mode in ("scalar","affine_rank","product_rank"):
                a=arrays[f"{regime}/{mode}"]
                effects[f"{regime}/{mode}"]={m:by_stratum(a[:,:,:,j]) for j,m in enumerate(metrics)
                           if m in ("gate","effective_transport","cut","sham","restoration")}
                for key in ("oracle","vote_oracle"):
                    j=metrics.index(key)
                    effects[f"{regime}/{mode}"][f"{key}_gain"]=by_stratum(a[:,:,:,2]-a[:,:,:,j])
        def pass_gate(name):
            s=paired[name]["all"]
            return s["mean"]>=.002 and s["document_ci"][0]>0 and min(s["per_seed"])>0
        product_tests={k:pass_gate(k) for k in paired if k.startswith("preserve:affine_rank_over_") and
                       k.endswith(("_base","_scalar"))}
        product_tests["preserve_over_free"]=paired["preserve_over_free"]["all"]["document_ci"][0]>0
        panel.update(scores=scores,paired=paired,effects=effects,decisions=product_tests)
        output[role]=panel
    write(out,dict(seal=sha(qual),results=output,validation=fit_out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    aggregate(a.run,a.out)
