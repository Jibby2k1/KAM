#!/usr/bin/env python3
"""Fit a ridge logistic reader to quarantined frozen 8K suffix states."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from prepare_kam_candidate_free_deletion import DECODE_CAP
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer

PROTOCOL = "kam-frozen-suffix-sufficiency-probe-v1"
WIDTH = 8192
LAYOUT = "8192-late"
BATCH = 4
ITERATIONS = 500
RIDGES = (.001, .01, .1, 1.)
READERS = ("protected","flash")
PROBES = ("abstain_token","linear_hidden")


def stable_fold(family):
    return int(sha256((PROTOCOL+":"+family).encode()).hexdigest(),16)%5


def panel(path, key):
    info=path/"manifest.json"
    source=read(info)
    data=path/f"tokens-{key}.json"
    pin=source["input_sha256"]
    assert digest(data)==(pin if isinstance(pin,str) else pin[key])
    rows=read(data)
    assert [(record["id"],record["status"]) for record in rows]==[
        (record["id"],s) for record in source["cases"] for s in ("present","missing")]
    assert all(len(cell["ids"])==WIDTH-DECODE_CAP for cell in rows)
    return info,source,rows


def freeze_inputs(root,work):
    tokenizer,token_hash=load_locked_tokenizer(root)
    paths={
        "fit":(work/"answer-abstention-fit",LAYOUT),
        "exact":(work/"candidate-free-deletion",str(WIDTH)),
        "native":(work/"native-generation",str(WIDTH)),
    }
    rows={mode:panel(*location) for mode,location in paths.items()}
    fit=rows["fit"][1]
    assert len(fit["cases"])==54
    expected={"exact":60,"native":116}
    for label,n in expected.items():
        manifest,note,_=rows[label]
        assert len(note["cases"])==n
        assert ((fit["reference_sha256"]["exact"]==digest(manifest)) if label=="exact" else
                (fit["reference_sha256"]["native"]==note["native_manifest_sha256"]))
        for key in ("id","family"):
            assert {r[key] for r in fit["cases"]}.isdisjoint(r[key] for r in note["cases"])
    assert all(spec["tokenizer_sha256"]==digest(token_hash) for _,spec,_ in rows.values())
    abstain=tokenizer.encode("INSUFFICIENT",add_special_tokens=False)
    assert len(abstain)>0
    return rows,abstain[0]


@torch.inference_mode()
def features(model,stack,rows,token):
    assert len(rows)%BATCH==0
    prefix=WIDTH-DECODE_CAP
    gathered, scalar=[],[]
    mask=torch.ones((BATCH,WIDTH),device="cuda",dtype=torch.bool)
    positions=torch.arange(WIDTH,device="cuda")[None].expand(BATCH,-1).contiguous()
    stack.context(mask,False)
    for first in range(0,len(rows),BATCH):
        buffer=torch.zeros((BATCH,WIDTH),device="cuda",dtype=torch.long)
        buffer[:,:prefix]=torch.tensor([row["ids"] for row in rows[first:first+BATCH]],device="cuda")
        with mixed_precision():
            hidden=model.model(input_ids=buffer,attention_mask=mask,position_ids=positions,
                               use_cache=False).last_hidden_state[:,prefix-1:prefix]
            vocab=model.lm_head(hidden).float()[:,0]
        assert torch.isfinite(hidden).all() and torch.isfinite(vocab).all()
        if first==0:
            changed=buffer.clone()
            changed[:,prefix:]=torch.arange(37,37+DECODE_CAP,device="cuda")
            with mixed_precision():
                other=model.model(input_ids=changed,attention_mask=mask,position_ids=positions,
                                  use_cache=False).last_hidden_state[:,prefix-1:prefix]
            assert torch.equal(hidden,other)
        gathered.append(hidden[:,0].cpu().float().numpy().astype(np.float64))
        scalar.append((-vocab.log_softmax(-1)[:,token]).cpu().numpy().astype(np.float64))
    return {"linear_hidden":np.concatenate(gathered),"abstain_token":np.concatenate(scalar)[:,None]}


def normalize(train,tests,kind):
    m=train.mean(axis=0)
    if kind=="linear_hidden":
        def transform(x):
            centered=x-m
            norms=np.linalg.norm(centered,axis=1,keepdims=True)
            assert (norms>0).all()
            return centered/norms
    else:
        sd=train.std(axis=0)
        assert sd[0]>0
        def transform(x):
            return np.clip((x-m)/sd,-3.,3.)/3.

    def with_bias(x):
        return np.column_stack((transform(x),np.ones(len(x))))

    return with_bias(train),[with_bias(x) for x in tests]


def probabilities(score):
    return np.exp(-np.logaddexp(0.,-score))


def optimize(x,labels,ridge,test):
    gram=x@x.T
    max_norm=float(np.diag(gram).max())
    step=1./(max_norm/4.+ridge)
    coef=np.zeros(len(labels),dtype=np.float64)
    for _ in range(ITERATIONS):
        delta=(probabilities(gram@coef)-labels)/len(labels)
        coef=(1.-step*ridge)*coef-step*delta
    return [values@x.T@coef for values in test]


def train_predict(features,labels,fold,kind,tables):
    scores={}
    for rho in RIDGES:
        cv=np.empty(len(labels))
        for fold_id in range(5):
            hold=fold==fold_id
            assert hold.any() and (~hold).any()
            x,(valid,)=normalize(features[~hold],[features[hold]],kind)
            cv[hold],=optimize(x,labels[~hold],rho,[valid])
        scores[rho]=float(np.mean(np.logaddexp(0.,(1.-2.*labels)*cv)))
    selected=min(RIDGES,key=lambda a:(scores[a],a))
    x,targets=normalize(features,[features,*tables],kind)
    *outputs,=optimize(x,labels,selected,targets)
    signed=(2.*labels-1.)
    gram=x@x.T
    certificate=np.linalg.lstsq(gram,signed,rcond=1e-10)[0]
    minimum=float((signed*(gram@certificate)).min())
    return {"cv_loss":{str(k):v for k,v in scores.items()},"ridge":selected,
            "probe_train_accuracy":float(np.mean((outputs[0]>0.)==labels)),
            "numeric_separator_minimum_training_margin":minimum}, outputs[1:]


def run(root,source,work,index):
    assert torch.cuda.get_device_name()==GPU
    seed,reader=tuple((s,p) for s in SEEDS for p in READERS)[index]
    _,meta,model,stack,_,attention=load_checkpoint(root,source,work,RUNS.index((seed,"evidence")))
    data,special=freeze_inputs(root,work)
    attention.mode=reader
    with attention.installed():
        features_by_panel={k:features(model,stack,rows,special) for k,(_,_,rows) in data.items()}
    n=len(data["fit"][1]["cases"])
    target=np.tile([1.,0.],n)
    folds=np.repeat([stable_fold(r["family"]) for r in data["fit"][1]["cases"]],2)
    report={}
    for label in PROBES:
        record, result=train_predict(features_by_panel["fit"][label],target,folds,label,
                                      [features_by_panel[m][label] for m in ("exact","native")])
        record["scored"]={m:[{"id":r["id"],"present_score":float(a),"missing_score":float(b)}
                                 for r,(a,b) in zip(data[m][1]["cases"],v.reshape(-1,2),strict=True)]
                           for m,v in zip(("exact","native"),result,strict=True)}
        report[label]=record
    write_json(work/f"frozen-suffix-probe-{seed}-{reader}.json",
          meta | {"protocol":PROTOCOL,"reader":reader,"width":WIDTH,"source_sha256":digest(Path(__file__)),
                  "fixtures":{k:digest(group[0]) for k,group in data.items()},"iterations":ITERATIONS,
                  "ridge_grid":RIDGES,"results":report})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for m in ("root","source","work"):
        p.add_argument(m,type=Path)
    p.add_argument("index",type=int,choices=range(len(SEEDS)*len(READERS)))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index)
