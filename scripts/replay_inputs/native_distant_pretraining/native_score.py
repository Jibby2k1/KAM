"""Aggregate paired held and learning-trajectory scores without raw text."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_tape import sha, write
from qualify_fit import AGES, MODES, SEEDS, TOL


def read(path):
    return json.loads(path.read_text())


def draws(n):
    rng=np.random.default_rng(794031)
    return (rng.integers(n,size=(20000,n)),rng.integers(len(SEEDS),size=(20000,len(SEEDS))))


def summary(nums, denom, indices):
    doc, seeds=indices
    assert nums.shape==denom.shape
    assert np.array_equal(denom[0],denom[1]) and np.array_equal(denom[0],denom[2])
    weights=denom[0]
    if not weights.sum():
        return None
    per_seed=nums.sum(axis=1)/weights.sum()
    valid=weights[doc].sum(axis=1)>0
    doc,seeds=doc[valid],seeds[valid]
    sample=nums[:,doc].sum(axis=2)/weights[doc].sum(axis=1)
    paired=sample.mean(axis=0)
    crossed=np.take_along_axis(sample.T,seeds,axis=1).mean(axis=1)
    return dict(mean=float(per_seed.mean()),per_seed=per_seed.tolist(),targets=int(weights.sum()),
                documents=int((weights>0).sum()),doc_ci95=np.quantile(paired,[.025,.975]).tolist(),
                seed_document_sensitivity95=np.quantile(crossed,[.025,.975]).tolist())


def aggregate(run,out):
    qualification=run/"QUALIFIED.json"
    seal=read(qualification)
    result,history={},{}
    docs=None
    for mode in MODES:
        for seed in SEEDS:
            fit=run/f"fit-{seed}-{mode}.json"
            held=read(run/f"test-{seed}-{mode}.json")
            assert held["fit"]==sha(fit)==seal["fit"][fit.name]
            assert held["qualification"]==sha(qualification)
            assert held["tape"]==seal["tape"]
            a=held["held"]
            assert a["max_sham"]<=TOL and a["max_restore"]<=TOL
            if docs is None:
                docs=sorted(a["groups"],key=int)
                strata,metrics=a["strata"],a["metrics"]
            assert docs==sorted(a["groups"],key=int) and strata==a["strata"] and metrics==a["metrics"]
            result.setdefault(mode,[]).append([a["groups"][k] for k in docs])
            history.setdefault(mode,[]).append(read(fit)["trace"])
    assert docs is not None
    count=read(run/"count-test.json")
    assert count["qualification"]==sha(qualification) and count["tape"]==seal["tape"]
    assert count["selection"]==sha(run/"count-fit.json")
    assert set(count["groups"])==set(docs)
    idx=draws(len(docs))
    count_table=np.array([count["groups"][k] for k in docs])
    nets={k:np.asarray(v) for k,v in result.items()}
    den=nets["short"][...,0]
    assert all(np.array_equal(a[...,0],den) for a in nets.values())
    assert np.array_equal(count_table[:,0],den[0,:,0])
    primary=(("product","fixed"),("product","affine"))
    comparisons={}
    for proposed,base in (*primary,("fixed","local"),("fixed","short"),("product","wide"),("wide","short")):
        delta=nets[base][...,1]-nets[proposed][...,1]
        comparisons[proposed+"_over_"+base]={s:summary(delta[:,:,i],den[:,:,i],idx) for i,s in enumerate(strata)}
    count_comparisons={k:summary(count_table[None,:,1]-v[:,:,0,1],den[:,:,0],idx) for k,v in nets.items()}
    rows={mode:{s:{m:summary(values[:,:,i,j],den[:,:,i],idx) for j,m in enumerate(metrics) if j}
                for i,s in enumerate(strata)} for mode,values in nets.items()}
    histories={}
    for mode, trace in history.items():
        histories[mode]={str(a):dict(
            targets=trace[0][str(a)]["targets"],
            nll=[t[str(a)]["dev"]["nll"] for t in trace],
            weights=[t[str(a)]["memory"] for t in trace],
            seconds=[t[str(a)]["measured_optimizer_seconds"] for t in trace],
            strata=[np.stack(list(t[str(a)]["dev"]["groups"].values())).sum(axis=0).tolist() for t in trace])
            for a in AGES}
    outcomes={}
    for proposed,base in primary:
        key=proposed+"_over_"+base
        c=comparisons[key]["all"]
        outcomes[key]=c["mean"]>=.002 and c["doc_ci95"][0]>0 and min(c["per_seed"])>0
    delta=comparisons["fixed_over_local"]["all"]
    causal=rows["product"]["paired_edit"]["removed"]
    dev_causal=np.asarray(histories["product"][str(AGES[-1])]["strata"])[:,strata.index("paired_edit")]
    dev_r=np.asarray(histories["fixed"][str(AGES[-1])]["nll"])
    dev_l=np.asarray(histories["local"][str(AGES[-1])]["nll"])
    outcomes["distant_mechanism"]=delta["doc_ci95"][0]>0 and causal["doc_ci95"][0]>0 and bool(
        (dev_r<dev_l).all() and (dev_causal[:,metrics.index("removed")]>0).all())
    write(out,dict(tape=seal["tape"],qualification=sha(qualification),scores=rows,
                   comparisons=comparisons,count_nll=count["nll"],count_comparisons=count_comparisons,
                   count_order=count["order"],count_strength=count["strength"],strata=strata,metrics=metrics,
                   dev=histories,decisions=outcomes,documents=len(docs),targets=int(den[0,:,0].sum())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    aggregate(a.run,a.out)
