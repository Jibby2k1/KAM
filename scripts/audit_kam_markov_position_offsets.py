#!/usr/bin/env python3
"""Keep the causal history fixed and perturb the absolute positional phase."""

import argparse
from itertools import product
from math import log
from pathlib import Path

import numpy as np
import torch
from torch import nn

from kam.data.markov_induction import episodes,posterior_predictive
from kam_learning_dynamics_markov import STATES,construct,hash_file
from kam_markov_posterior_training import ARMS,OBJECTIVES,SEEDS,STEPS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL="kam-ld04-markov-absolute-position-v1"
N=384
SEED=572769
WIDTHS=(64,128)


def variants(width):
    common=("native","offset64","offset128","position-off")
    return common if width==64 else (*common,"align-final-phase","compress-phase")


def panel(width):
    raw=episodes(split="test",seed=SEED,batch=width,rows=N,states=STATES,width=width,concentration=.5)
    post=posterior_predictive(raw.symbols[:,:-1],np.full((STATES,STATES),.5))[:,-1]
    return raw,post


def freeze(work,parent):
    pinned=parent/"ld-posterior-manifest.json"
    info=read(pinned)
    excluded=set(sum(info["matrix_ids"].values(),[]))
    new=[list(panel(w)[0].matrix_ids()) for w in WIDTHS]
    assert len(set(new[0]+new[1]+list(excluded)))==len(excluded)+2*N
    exhibits={}
    for seed in SEEDS:
        record=parent/f"ld-posterior-{seed}.json"
        row=read(record)
        assert row["manifest_sha256"]==hash_file(pinned)
        exhibits[str(seed)]={"receipt":hash_file(record),"snapshots":{k:v["trace"][str(STEPS)]["snapshot"]
                             for k,v in row["outcomes"].items()}}
    write_json(work/"ld-position-manifest.json",{"protocol":PROTOCOL,"source_sha256":hash_file(Path(__file__)),
               "parent_sha256":hash_file(pinned),"locks":exhibits,"matrices":dict(zip(map(str,WIDTHS),new,strict=True)),
               "variants":{str(w):variants(w) for w in WIDTHS},"primary_change_nats":.02})


class ShiftedPositions(nn.Module):
    def __init__(self,d_model,width,mode):
        super().__init__()
        t=torch.arange(width,dtype=torch.float32)
        if mode.startswith("offset"):
            t=t+int(mode[len("offset"):])
        elif mode=="align-final-phase":
            t=t+(64-width)
        elif mode=="compress-phase":
            t=t*63/(width-1)
        elif mode!="position-off":
            raise ValueError(mode)
        frequency=torch.exp(torch.arange(0,d_model,2,dtype=torch.float32)*(-log(10000.)/d_model))
        p=torch.empty((width,d_model),dtype=torch.float32)
        p[:,0::2]=(t[:,None]*frequency).sin()
        p[:,1::2]=(t[:,None]*frequency).cos()
        if mode=="position-off":
            p.zero_()
        self.register_buffer("values",p,persistent=False)

    def forward(self,x):
        assert x.shape[-2:] == self.values.shape
        return x+self.values.to(dtype=x.dtype,device=x.device)


def run(work,parent,seed):
    path=work/"ld-position-manifest.json"
    plan=read(path)
    assert plan["protocol"]==PROTOCOL and plan["source_sha256"]==hash_file(Path(__file__))
    pinned=parent/"ld-posterior-manifest.json"
    assert plan["parent_sha256"]==hash_file(pinned)
    identity=plan["locks"][str(seed)]
    assert identity["receipt"]==hash_file(parent/f"ld-posterior-{seed}.json")
    data={w:panel(w) for w in WIDTHS}
    assert all(list(r[0].matrix_ids())==plan["matrices"][str(w)] for w,r in data.items())
    device=torch.device("cuda")
    results={}
    with torch.inference_mode():
        for arm,obj in product(ARMS,OBJECTIVES):
            label=f"{arm}-{obj}"
            artifact=parent/"snapshots"/f"{seed}-{label}"/f"{STEPS}.pt"
            assert hash_file(artifact)==identity["snapshots"][label]
            model=construct(seed,arm,device).eval()
            model.load_state_dict(torch.load(artifact,map_location="cpu",weights_only=True)["model"])
            original=model.position
            results[label]={}
            for width,(raw,post) in data.items():
                tokens=torch.as_tensor(raw.symbols[:,:-1],device=device)
                y=raw.symbols[:,-1]
                baseline=None
                cells={}
                for mode in variants(width):
                    model.position=original if mode=="native" else ShiftedPositions(model.config.d_model,width,mode).to(device)
                    scores=np.concatenate([model(x)[:,-1].double().log_softmax(-1).cpu().numpy() for x in tokens.split(128)])
                    if baseline is None:
                        baseline=scores
                    cells[mode]={"oracle_kl":(post*(np.log(post)-scores)).sum(-1).tolist(),
                                 "native_kl":(np.exp(baseline)*(baseline-scores)).sum(-1).tolist(),
                                 "sampled_accuracy":float((scores.argmax(-1)==y).mean())}
                results[label][str(width)]=cells
    write_json(work/f"ld-position-{seed}.json",{"protocol":PROTOCOL,"source_sha256":plan["source_sha256"],
               "manifest_sha256":hash_file(path),"seed":seed,"gpu":torch.cuda.get_device_name(),
               "torch":str(torch.__version__),"results":results})


def report(work,output):
    manifest=work/"ld-position-manifest.json"
    plan=read(manifest)
    assert plan["source_sha256"]==hash_file(Path(__file__)) and plan["protocol"]==PROTOCOL
    raw={manifest.stem:hash_file(manifest)}
    rows=[]
    for seed in SEEDS:
        p=work/f"ld-position-{seed}.json"
        r=read(p)
        assert r["seed"]==seed and r["manifest_sha256"]==hash_file(manifest) and r["source_sha256"]==plan["source_sha256"]
        rows.append(r)
        raw[p.stem]=hash_file(p)
    assert len({(x["gpu"],x["torch"]) for x in rows})==1
    draws=np.random.default_rng(SEED).integers(N,size=(10000,N))
    report={}
    for prefix,kind,w in product(ARMS,OBJECTIVES,WIDTHS):
        label=f"{prefix}-{kind}"
        data=[row["results"][label][str(w)] for row in rows]
        baseline=np.stack([r["native"]["oracle_kl"] for r in data])
        effects={}
        for mode in variants(w):
            x=np.stack([r[mode]["oracle_kl"] for r in data])
            delta=x-baseline
            effects[mode]={"mean_oracle_kl":float(x.mean()),
                           "mean_delta_kl":float(delta.mean()),"paired_seed_delta":delta.mean(axis=1).tolist(),
                           "paired95":np.quantile(delta.mean(axis=0)[draws].mean(axis=1),(.025,.975)).tolist(),
                           "predictive_kl_from_native":float(np.mean([r[mode]["native_kl"] for r in data]))}
        report.setdefault(label,{})[str(w)]=effects
    v=report["K1-posterior"]["128"]["align-final-phase"]
    suggest=v["mean_delta_kl"]<=-.02 and v["paired95"][1]<0 and sum(x<0 for x in v["paired_seed_delta"])>=2
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"test_n":N,"phase_alignment_gate":suggest,"results":report})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.target)
    elif a.phase=="run":
        assert a.seed in SEEDS
        torch.set_float32_matmul_precision("highest")
        run(a.work,a.target,a.seed)
    else:
        report(a.work,a.target)
