"""Fit paired six-coefficient heads and seal dev-selected checkpoints."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fiber_model import FEATURES, MODES, OBJECTIVES, load, p_gold, read, sha, train_loss, write

BACKBONES=("distil","neo")
SEEDS=(187,491,769)
STEPS=(0,16,64,192)
BATCH=512
DEV_EXTRA={"fed-20250319","fed-20250917","pg-alcott","pg-braddon"}
ARRAYS=("record","group","w","hit","common","coeff")


def scoring_lock(work):
    rules=read(work/"SCORE_LOCK.json")
    files={
        "capture":"CAPTURE_LOCK.json",
        "fit":"fit_fiber.py", "score":"score_fiber.py", "model":"fiber_model.py",
        "protocol":"PROTOCOL.md", "training":"TRAIN_REGISTRY.json",
    }
    for key,path in files.items():
        assert sha(work/path)==rules[key], path
    return rules


def build_registry(parent):
    leaves=read(parent/"HOLDOUT_SEAL.json")
    input_roster={}
    for label,folder in (("parent",parent),("replacement",parent/"replacement")):
        docs=read(folder/"sources.json")["domains"]
        for key,row in docs.items():
            if key in leaves["dropped"] or (label=="replacement" and row["role"]!="held"):
                continue
            assert key not in input_roster
            input_roster[key]=dict(folder=label,genre=row["genre"],tape=row["sha256"],targets=row["targets"],
                                   role="dev" if row["role"]=="dev" or key in DEV_EXTRA else "train")
    assert len(input_roster)==34
    assert sum(k["role"]=="dev" for k in input_roster.values())==7
    return dict(domains=input_roster, parent_seal=sha(parent/"HOLDOUT_SEAL.json"))


def loggain(dev, mode, coefficients):
    out={}
    for key, row in dev.items():
        base=row["common"]+row["coeff"]*(row["w"]*row["hit"]).sum(1)
        models=[p_gold(row,mode,t) for t in coefficients]
        out[key]=float(np.log(np.mean(models,axis=0)/base).mean())
    genres=[np.mean([out[k] for k,row in dev.items() if row["source"]==genre])
            for genre in ("books","press")]
    return float(np.mean(genres)),out


def representative(train, seed):
    hit_weight=train["w"]*train["hit"]
    cumulative=hit_weight.cumsum(1)
    random=np.random.default_rng(seed+9001).random(len(hit_weight))[:,None]
    threshold=cumulative[:,-1:]*random
    selected=np.argmax(cumulative>threshold,axis=1)
    active=train["hit"].any(1)
    assert np.all(train["hit"][np.arange(len(selected))[active],selected[active]])
    return torch.from_numpy(selected)


def trajectory(train, tensors, mode, objective, seed):
    records=len(train["w"])
    wanted=representative(train, seed) if objective=="representative" else None
    optimizer_rng=np.random.default_rng(seed)
    theta=torch.zeros(len(FEATURES),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([theta], lr=.012, betas=(.9,.999), eps=1e-8)
    outputs={0:theta.detach().tolist()}
    for age in range(1,STEPS[-1]+1):
        ids=optimizer_rng.integers(records,size=BATCH)
        mini={k:data[ids] for k,data in tensors.items() if k==mode or k not in MODES}
        opt.zero_grad(set_to_none=True)
        loss=train_loss(theta,mini,wanted[ids] if wanted is not None else None,mode,objective)
        (loss+.00005*theta.square().sum()).backward()
        opt.step()
        if age in STEPS:
            outputs[age]=theta.detach().tolist()
    return outputs


def fit_one(train, dev):
    arrays={k:np.concatenate([d[k] for d in train.values()]) for k in ARRAYS}
    tensors={k:torch.from_numpy(x) for k,x in arrays.items()}
    fitted={}
    for mode in MODES:
        for objective in OBJECTIVES:
            fits={seed:trajectory(arrays,tensors,mode,objective,seed) for seed in SEEDS}
            scores={}
            for step in STEPS:
                gain, docs=loggain(dev,mode,[np.asarray(v[step]) for v in fits.values()])
                scores[step]=dict(gain=gain,docs=docs)
            age=max(STEPS,key=lambda step:scores[step]["gain"])
            fitted[f"{mode}/{objective}"]=dict(checkpoint=age,dev=scores,parameters=fits)
    assert fitted["group/token"]==fitted["group/representative"]
    return fitted


def run(parent, work, output):
    scoring_lock(work)
    doc_registry=build_registry(parent)
    assert doc_registry==read(work/"TRAIN_REGISTRY.json")
    report={}
    for model in BACKBONES:
        data={}
        for name,row in doc_registry["domains"].items():
            path=parent if row["folder"]=="parent" else parent/"replacement"
            data[name]=load(path,model,name,row["tape"],row["genre"])
        train={k:v for k,v in data.items() if doc_registry["domains"][k]["role"]=="train"}
        dev={k:v for k,v in data.items() if doc_registry["domains"][k]["role"]=="dev"}
        report[model]=dict(arms=fit_one(train,dev),source_receipts={k:d["receipt"] for k,d in data.items()})
    write(output,dict(lock=sha(work/"SCORE_LOCK.json"),models=report,doc_registry=doc_registry))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.parent,a.work,a.out)
