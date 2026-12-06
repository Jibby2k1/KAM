"""Decompose cross-regime agreement into successor and duplicate-record terms."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from probe import sha
from train_regimes import PANELS, SEEDS, STEPS, VIEWS, data_for, distribution


def decompose(p, q, values, mask):
    """Return half-symmetrized KL on records and its exact label-chain components."""
    safe_p=np.where(mask,p,1.)
    safe_q=np.where(mask,q,1.)
    lp=np.log(safe_p)-np.log(safe_q)
    record=.5*np.sum((safe_p-safe_q)*lp,axis=-1)
    same=(values[...,None]==values[...,None,:]) & mask[...,None] & mask[...,None,:]
    labels_p=(same*p[:,None,:]).sum(-1)
    labels_q=(same*q[:,None,:]).sum(-1)
    label_lp=np.log(np.where(mask,labels_p,1.))-np.log(np.where(mask,labels_q,1.))
    # Summing each record's coefficient counts its successor's mass once.
    emission=.5*np.sum((p-q)*label_lp,axis=-1)
    within=.5*np.sum((p-q)*(lp-label_lp),axis=-1)
    np.testing.assert_allclose(record,emission+within,atol=1e-12,rtol=0)
    assert (emission>=-1e-12).all() and (within>=-1e-12).all()
    return np.stack([record,emission,within],axis=-1)


def run(base, context, work):
    fitfile=work/"fit-lock.json"
    fit=json.loads(fitfile.read_text())
    assert fit["code"]==sha(Path(__file__).with_name("train_regimes.py"))
    model=base/"subword-occurrence-write/model"
    lock=json.loads((context/"fresh/fit-lock.json").read_text())
    assert sha(model/"tokenizer.json")==lock["tokenizer"] and sha(model/"model.safetensors")==lock["model_weights"]
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    emb=load_file(model/"model.safetensors")["transformer.wte.weight"]
    stats={}
    for name in PANELS:
        d=data_for(name,base,context,work,tok,emb)
        stats[name]={}
        rows=np.arange(len(d["row"]))
        folds=([rows[np.array([fit["groups"][g]==i for g in d["group"]])] for i in range(5)]
               if name=="dev" else [rows])
        duplicate=(((d["values"][...,None]==d["values"][...,None,:]) & d["mask"][...,None] & d["mask"][...,None,:])
                   .sum(-1).max(-1)>1)
        for seed in SEEDS:
            histories=fit["seeds"][str(seed)]["folds"] if name=="dev" else [fit["seeds"][str(seed)]["all"]]
            stats[name][str(seed)]={}
            for step in STEPS:
                stats[name][str(seed)][str(step)]={}
                for arm in ("shared","stable"):
                    measures=np.empty((len(rows),3))
                    for fit_history, ix in zip(histories,folds):
                        p,q=(distribution(d,fit_history,step,arm,k,ix) for k in VIEWS)
                        measures[ix]=decompose(p,q,d["values"][ix],d["mask"][ix])
                    np.testing.assert_allclose(measures[~duplicate,2],0.,atol=1e-14,rtol=0)
                    stats[name][str(seed)][str(step)][arm]={
                        "n":len(rows),"duplicate_rows":int(duplicate.sum()),
                        "record_emission_within_mean":measures.mean(0).tolist()}
    return dict(fit_lock=sha(fitfile),panels=stats)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("context",type=Path)
    cli.add_argument("work",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    a.out.write_text(json.dumps(run(a.base,a.context,a.work),indent=2,sort_keys=True)+"\n")
