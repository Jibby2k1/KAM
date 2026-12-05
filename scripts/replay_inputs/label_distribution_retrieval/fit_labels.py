"""Replay the fixed lookup task with stronger and weaker payload coverage."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from label_balance import all_panels
from larger import panel as nine_panel
from model import KINDS
from panel import WIDTH, digest, make, verify
from regime import REGIMES, alter, audit, layout_sha, plan
from run import (AGES, ARCHIVED_DEV, ARCHIVED_TRAIN, GROUPS, SEEDS, build, count, geometry,
                 init_digest, metrics, parsed, symbolic, write)


def pause(device):
    if device.type=="cuda":
        torch.cuda.synchronize()
    return perf_counter()


def fit(root,seed,device,short=False):
    ages=(0,2,4) if short else AGES
    original=make(np.random.default_rng(seed+35000),ages[-1]*GROUPS,WIDTH,"train")
    verify(original,"train")
    dev=make(np.random.default_rng(182273),16 if short else 256,WIDTH,"dev",True)
    verify(dev,"dev")
    base=digest(original)
    dev_seal=digest(dev)
    if not short:
        assert (base,dev_seal)==(ARCHIVED_TRAIN[seed],ARCHIVED_DEV)
    assignment=plan(len(original[0]),seed)
    ddev=parsed(dev,device)
    folder=root/str(seed)
    folder.mkdir(exist_ok=False,parents=True)
    marks={kind:init_digest(build(seed,f"{kind}_answer")) for kind in KINDS}
    assert len(set(marks.values()))==1
    receipt={"layout_sha256":layout_sha(original),"archived_train_sha256":base,
             "dev_sha256":dev_seal,"targets":len(original[1].reshape(-1)),
             "initial":marks,"steps":ages[-1],"regimes":{}}
    for regime in REGIMES:
        tape=alter(original,regime,assignment)
        info=audit(original,tape,regime,assignment)
        seal=digest(tape)
        if regime=="historical":
            assert seal==base
        dtrain=parsed(tape,device)
        measurements={}
        for kind in KINDS:
            net=build(seed,f"{kind}_answer").to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=device.type=="cuda")
            checkpoints={}
            start=pause(device)
            elapsed=0.
            loss_list=[]
            for step in range(ages[-1]+1):
                if step in ages:
                    elapsed+=pause(device)-start
                    checkpoints[step]=metrics(net,ddev,checkerboard=True,diagnostics=False)
                    path=folder/f"{regime}-{kind}-{step}.pt"
                    temp=path.with_suffix(".pending")
                    torch.save({"weights":net.state_dict(),"arm":kind,"source":regime,
                                "seed":seed,"age":step,"train_sha256":seal},temp)
                    temp.replace(path)
                    start=pause(device)
                if step==ages[-1]:
                    break
                net.train()
                s=slice(step*GROUPS*2,(step+1)*GROUPS*2)
                k,q,v,y,g,_=(z[s] for z in dtrain)
                answer,score=net(k,q,v)
                loss=F.cross_entropy(answer,y)+0.*F.cross_entropy(score,g)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_list.append(loss.detach())
            assert torch.isfinite(torch.stack(loss_list)).all()
            measurements[kind]={"dev":checkpoints,"parameters":count(net),"optimizer_seconds":elapsed}
            print(seed,regime,kind,checkpoints[ages[-1]],flush=True)
        receipt["regimes"][regime]={"audit":info,"train_sha256":seal,"scores":measurements}
    write(folder/"fit.safe.json",receipt)


def held(root,seed,device,short=False):
    ages=(0,2,4) if short else AGES
    for s in ((seed,) if short else SEEDS):
        assert (root/str(s)/"fit.safe.json").is_file()
    primary=make(np.random.default_rng(812787),13 if short else 512,WIDTH,"test",True)
    verify(primary,"test")
    cases={"checkerboard":primary, "nine_records":nine_panel(13 if short else 512),
           **all_panels(13 if short else 128)}
    data={name:parsed(p,device) for name,p in cases.items()}
    result={"panels":{name:digest(p) for name,p in cases.items()},
            "pairs":{name:int(p[0].shape[0]*p[0].shape[1]) for name,p in cases.items()},
            "symbolic":{name:symbolic(p) for name,p in data.items()},"regimes":{}}
    folder=root/str(seed)
    provenance=json.loads((folder/"fit.safe.json").read_text())
    for regime in REGIMES:
        output={}
        for kind in KINDS:
            net=build(seed,f"{kind}_answer").to(device).eval()
            trace={}
            for age in ages:
                state=torch.load(folder/f"{regime}-{kind}-{age}.pt",weights_only=True,map_location="cpu")
                assert (state["seed"],state["age"],state["arm"],state["source"],state["train_sha256"])==(
                    seed,age,kind,regime,provenance["regimes"][regime]["train_sha256"])
                net.load_state_dict(state["weights"])
                with torch.inference_mode():
                    r=net.forced(torch.tensor([0,1],device=device)).double()
                    m=r[:,1]-r[:,0]
                    field=geometry(net)
                trace[age]={"value_center":m.mean().item(),"value_direction":((m[1]-m[0])/2).item(),
                            "diagonal_gap":field["diagonal_gap"],"symbol_top1":field["symbol_top1"],
                            **({"field_affinities":field["affinities"]} if age in (ages[0],ages[-1]) else {}),
                            "eval":{name:metrics(net,p,checkerboard=name=="checkerboard")
                                    for name,p in data.items()}}
            output[kind]=trace
        result["regimes"][regime]=output
    write(folder/"held.safe.json",result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("fixture","fixture_cuda","fit","held"))
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.role.startswith("fixture"):
        device=torch.device("cuda" if a.role=="fixture_cuda" else "cpu")
        fit(a.root,a.seed,device,short=True)
        held(a.root,a.seed,device,short=True)
    elif a.role=="fit":
        fit(a.root,a.seed,torch.device("cuda"))
    else:
        held(a.root,a.seed,torch.device("cuda"))
