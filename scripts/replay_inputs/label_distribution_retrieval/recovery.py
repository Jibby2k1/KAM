"""Matched from-scratch and warm recovery paths under independent labels."""
from argparse import ArgumentParser
from collections import OrderedDict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from label_balance import all_panels
from larger import panel as nine_panel
from panel import WIDTH, digest, make, verify
from regime import alter, audit, layout_sha, plan
from run import GROUPS, SEEDS, build, metrics, parsed, write

ARMS=("retain","reset_address","reset_reader","cold")
AGES=(0,16,64,256,1024,2048)
ADDRESS=frozenset({"query","key"})


def initialize(seed,arm,old):
    net=build(seed,"dot_answer")
    first=net.state_dict()
    assert set(first)==set(old)
    if arm=="retain":
        net.load_state_dict(old)
    elif arm in ("reset_address","reset_reader"):
        retain=ADDRESS if arm=="reset_reader" else set(first)-ADDRESS
        net.load_state_dict(OrderedDict((key,old[key] if key in retain else v) for key,v in first.items()))
    elif arm!="cold":
        raise ValueError(arm)
    return net


def structural_rows(view):
    words,_,_,_,slots=view
    original=words[:,0,0].copy()
    np.put_along_axis(original,slots[:,0],0,axis=1)
    return original


def train(stage,seed,device,short=False):
    ages=(0,2,4) if short else AGES
    hist=4 if short else 4096
    original=make(np.random.default_rng(seed+809701),ages[-1]*GROUPS,WIDTH,"train")
    dev=make(np.random.default_rng(182273),16 if short else 256,WIDTH,"dev",True)
    before=make(np.random.default_rng(seed+35000),hist*GROUPS,WIDTH,"train")
    verify(original,"train")
    verify(dev,"dev")
    prior=stage/"rows"/str(seed)
    provenance=json.loads((prior/"fit.safe.json").read_text())
    old=torch.load(prior/f"historical-dot-{hist}.pt",weights_only=True,map_location="cpu")
    assert (old["seed"],old["age"],old["source"],old["arm"],old["train_sha256"])==(
        seed,hist,"historical","dot",provenance["archived_train_sha256"])
    assert digest(before)==provenance["archived_train_sha256"]
    observed={row.tobytes() for row in structural_rows(before)}
    assert not any(row.tobytes() in observed for row in structural_rows(original))
    assignments=plan(len(original[0]),seed+809701)
    tape=alter(original,"iid_full",assignments)
    info=audit(original,tape,"iid_full",assignments)
    seals={"layout_sha256":layout_sha(tape),"train_sha256":digest(tape),"audit":info,
           "historical_sha256":old["train_sha256"],"steps":ages[-1]}
    inp=parsed(tape,device)
    ddev=parsed(dev,device)
    root=stage/"recovery"/str(seed)
    root.mkdir(parents=True,exist_ok=False)
    for arm in ARMS:
        net=initialize(seed,arm,old["weights"]).to(device)
        optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=device.type=="cuda")
        for step in range(ages[-1]+1):
            if step in ages:
                summar=metrics(net,ddev,checkerboard=True,diagnostics=False)
                print(seed,arm,step,summar,flush=True)
                path=root/f"{arm}-{step}.pt"
                tmp=path.with_suffix(".pending")
                torch.save({"weights":net.state_dict(),"seed":seed,"step":step,"arm":arm,
                            "train_sha256":seals["train_sha256"]},tmp)
                tmp.replace(path)
            if step==ages[-1]:
                break
            net.train()
            batch=slice(step*GROUPS*2,(step+1)*GROUPS*2)
            k,q,v,y,g,_=(z[batch] for z in inp)
            prediction,route=net(k,q,v)
            loss=F.cross_entropy(prediction,y)+0.*F.cross_entropy(route,g)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        assert torch.isfinite(loss)
    write(root/"fit.safe.json",{**seals,"targets":len(inp[3]),"arms":ARMS})


def held(stage,seed,device,short=False):
    ages=(0,2,4) if short else AGES
    for s in (seed,) if short else SEEDS:
        assert (stage/"recovery"/str(s)/"fit.safe.json").is_file()
    cb=make(np.random.default_rng(812787),13 if short else 512,WIDTH,"test",True)
    sets={"checkerboard":cb,"nine_records":nine_panel(13 if short else 512),
          **all_panels(13 if short else 128)}
    data={name:parsed(v,device) for name,v in sets.items()}
    stored=stage/"recovery"/str(seed)
    auth=json.loads((stored/"fit.safe.json").read_text())
    results={"panels":{name:digest(v) for name,v in sets.items()},"arms":{}}
    for arm in ARMS:
        net=build(seed,"dot_answer").to(device).eval()
        history={}
        for step in ages:
            ck=torch.load(stored/f"{arm}-{step}.pt",weights_only=True,map_location="cpu")
            assert (ck["seed"],ck["step"],ck["arm"],ck["train_sha256"])==(
                seed,step,arm,auth["train_sha256"])
            net.load_state_dict(ck["weights"])
            with torch.inference_mode():
                forced=net.forced(torch.tensor([0,1],device=device)).double()
                margin=forced[:,1]-forced[:,0]
            history[step]={"orientation":((margin[1]-margin[0])/2).item(),
                           "bias":margin.mean().item(),
                           "eval":{name:metrics(net,x,checkerboard=name=="checkerboard")
                                   for name,x in data.items()}}
        results["arms"][arm]=history
    write(stored/"held.safe.json",results)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("fixture","fit","held"))
    p.add_argument("stage",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.role=="fixture":
        train(a.stage,a.seed,torch.device("cpu"),short=True)
        held(a.stage,a.seed,torch.device("cpu"),short=True)
    elif a.role=="fit":
        train(a.stage,a.seed,torch.device("cuda"))
    else:
        held(a.stage,a.seed,torch.device("cuda"))
