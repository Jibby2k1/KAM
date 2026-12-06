"""Matched output-aware fit using exact precomputed teacher moments."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from learn_capture import load_model
from learn_fit import (AGES,BATCH,SCALES,Predictor,calibration,declist,load,
                       weights_tensor,x_fields)
from learn_score import signature
from prepare import sha_file
from readout import SEEDS,read,write


ARMS=("query","identity","ordered")


def modelset(train,mse,seed):
    started={}
    for arm in ARMS:
        ref=mse["arms"][arm]
        normal=weights_tensor(ref["standard"])
        raw=x_fields(train,"pca",arm)
        x=(raw-normal["mean"])/normal["std"]
        torch.manual_seed(seed)
        m=Predictor(x.shape[1]).cuda()
        optim=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
        started[arm]=dict(x=x,standard=normal,model=m,optim=optim,trace={})
    return started


def run(prior,previous,root,seed):
    sealed=read(root/"SEALED.json")
    assert sealed==signature(root,previous)
    ref_path=root/"fits"/f"pca-{seed}.json"
    assert sha_file(ref_path)==sealed["fits"][f"pca-{seed}"]
    mse=read(ref_path)
    source=root/"output_objective"/"train-moments.npz"
    source_stamp=read(source.with_suffix(".json"))
    assert sha_file(source)==source_stamp["sha256"] and source_stamp["input_role"]==sealed["features"]["train"]
    with np.load(source,allow_pickle=False) as z:
        teacher=torch.as_tensor(z["teacher_moment"],device="cuda")
    train,valid=(load(root,role) for role in ("train","validation"))
    mod,_=load_model(prior)
    dec=mod.get_output_embeddings().weight.detach().float()
    del mod
    with np.load(root/"basis.npz",allow_pickle=False) as z:
        lift=dec@torch.as_tensor(z["pca"],device="cuda")
    groups=np.unique(train["group"])
    rng=np.random.default_rng(seed)
    selected=rng.choice(groups,round(.75*len(groups)),replace=False)
    ids=np.flatnonzero(np.isin(train["group"],selected))
    schedule=torch.as_tensor(rng.choice(ids,size=(AGES[-1],BATCH),replace=True),device="cuda")
    started=modelset(train,mse,seed)
    for age in range(AGES[-1]+1):
        if age in AGES:
            for arm in ARMS:
                row=started[arm]
                row["trace"][str(age)]=dict(kind="nonlinear",values=declist(row["model"].state_dict()))
        if age==AGES[-1]:
            break
        draw=schedule[age]
        with torch.no_grad():
            base=linear(train["short"][draw],dec).log_softmax(-1)
            tm=teacher[draw]
        for arm in ARMS:
            row=started[arm]
            opt=row["optim"]
            dy=row["model"](row["x"][draw])*row["standard"]["target_scale"]
            lognorm=(base+linear(dy,lift)).logsumexp(-1)
            output_loss=(lognorm-(dy*tm).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            output_loss.backward()
            torch.nn.utils.clip_grad_norm_(row["model"].parameters(),1.)
            opt.step()
    final={}
    for arm in ARMS:
        row=started[arm]
        screen=calibration(valid,dec,lift,x_fields(valid,"pca",arm),row["standard"],list(row["trace"].items()),"pca")
        loss,stamp,scale=min((cell["nll"][str(s)],cell["name"],s) for cell in screen for s in SCALES)
        final[arm]=dict(selected=dict(name=stamp,loss=loss,scale=scale,fit=row["trace"][stamp]),
                         standard=declist(row["standard"]),traces=screen,
                         mse_selected={k:mse["arms"][arm]["selected"]["nonlinear"][k] for k in ("name","loss","scale")})
    path=root/"output_objective"/"fits"
    path.mkdir(exist_ok=True)
    write(path/f"{seed}.json",dict(seed=seed,arms=final,prior_fit=sha_file(ref_path),
         prior_seal=sha_file(root/"SEALED.json"),teacher=sha_file(source.with_suffix(".json")),
         protocol=sha_file(root/"output_objective"/"PROTOCOL.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("prior","previous","root"):
        p.add_argument(key,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.previous,a.root,a.seed)
