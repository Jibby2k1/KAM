#!/usr/bin/env python3
"""Test dense-to-sparse routing and a larger value/key learning rate independently."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from audit_kam_mixed_support_use import turn_off
from kam.data.markov_induction import posterior_predictive
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ALPHA, OPTIONS, PANEL, STEP_BATCH, STEPS, TASKS, WIDTH, bundle_hash, file_hash, generate, measure, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld07-mixed-sparse-warmup-v1"
SEEDS = (810737, 810781, 810797)
MODES = tuple(product(("static","annealed"), (1,3)))
TRACE = (1,2,4,16,128,384,768,1024,2048,4096)
WIDTHS = (48,80)
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("scripts/kam_mixed_sparse_warmup.py","scripts/audit_kam_mixed_support_use.py",
           "scripts/kam_mixed_capability_acquisition.py","kam/memory/sparse_kam.py","kam/memory/routers.py")


def name(mode,multiplier):
    return f"{mode}-lr{multiplier}"


def topk(mode,step):
    if mode=="static" or step>=1024:
        return 4
    if step>=768:
        return 8
    return 16 if step>=384 else 32


def material(device=None):
    outcomes, ids = {},{}
    for width in WIDTHS:
        case = generate(810853, 633, PANEL, width)
        ids[str(width)] = {t:bundle_hash(*v) for t,v in zip(TASKS,case,strict=True)}
        if device is not None:
            y = posterior_predictive(case[0][0][:,1:].astype(np.int64),np.full((OPTIONS,OPTIONS),ALPHA))[:,-1]
            outcomes[width] = ([(torch.as_tensor(x,device=device,dtype=torch.long),v) for x,v in case], y)
    return ids,outcomes


def freeze(work):
    assert [topk("annealed",t) for t in (0,383,384,767,768,1023,1024)] == [32,32,16,16,8,8,4]
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json", {"protocol":PROTOCOL,"source_sha256":{p:file_hash(ROOT/p) for p in SOURCES},
              "paired_seeds":SEEDS,"modes":[name(*m) for m in MODES],"steps":STEPS,
              "memory_value_key_lr_multipliers":[1,3],"fixed_gate_and_backbone_lr":.001,
              "route_schedule":{"0":32,"384":16,"768":8,"1024":4},"eval_top_k":4,"test_sha256": material()[0],
              "primary":"incremental 48-token association NLL effect of disabling memory, annealed minus static, lr1",
              "practical_causal_utility":.005,"heldout_accuracy_guardrail_points":1})


def group(net,multiplier):
    extra = [p for layer in net.memory_layers for param,p in layer.named_parameters()
             if p.requires_grad and not param.startswith("gate.")]
    included = {id(p) for p in extra}
    base = [p for p in net.parameters() if p.requires_grad and id(p) not in included]
    assert len(included) == len(extra) and sum(p.numel() for p in extra+base) == sum(
        p.numel() for p in net.parameters() if p.requires_grad)
    return [{"params":base,"lr":.001},{"params":extra,"lr":multiplier*.001}]


def run(work,seed,smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    lock = work/"manifest.json"
    plan = read(lock)
    assert plan["protocol"]==PROTOCOL and all(file_hash(ROOT/p)==s for p,s in plan["source_sha256"].items())
    device=torch.device("cpu" if smoke else "cuda")
    n = 4 if smoke else STEPS
    data=generate(seed, 733, n*STEP_BATCH//len(TASKS), WIDTH)
    hashes={t:bundle_hash(*v) for t,v in zip(TASKS,data,strict=True)}
    x,y = (torch.as_tensor(np.stack([
        r[i].reshape(n,STEP_BATCH//len(TASKS),*r[i].shape[1:]) for r in data],axis=1).reshape(
            n,STEP_BATCH,*data[0][i].shape[1:]),dtype=torch.long,device=device) for i in (0,1))
    test_h, test = material(device)
    assert test_h == plan["test_sha256"]
    results = {}
    for route,mult in MODES:
        net = model(seed,"K1",device)
        optim = torch.optim.AdamW(group(net,mult),weight_decay=.01,fused=not smoke)
        memory=tuple(net.memory_layers)
        trace={}
        if not smoke:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        samples_time = 0.
        start = perf_counter()
        for t in range(n):
            k = topk(route,t)
            for layer in memory:
                layer.router.top_k=k
            optim.zero_grad(set_to_none=True)
            logits=net(x[t])[:,-1,:OPTIONS]
            loss=cross_entropy(logits,y[t])
            loss.backward()
            if t+1 in TRACE:
                if not smoke:
                    torch.cuda.synchronize()
                pause=perf_counter()
                trace[str(t+1)] = {"selected_width":k,"layers":[{
                    "nonzero_key_rows":int((l.keys.grad.abs().sum(-1)>0).sum()),
                    "nonzero_value_rows":int((l.experts.values.grad.abs().sum(-1)>0).sum()),
                    "gate":float(l.gate.scale.detach()),"gate_gradient":float(l.gate.logit.grad),
                } for l in memory]}
                samples_time += perf_counter()-pause
            optim.step()
        if not smoke:
            torch.cuda.synchronize()
        elapsed=perf_counter()-start-samples_time
        peak=torch.cuda.max_memory_allocated() if not smoke else 0
        for l in memory:
            l.router.top_k=4
        native=measure(net,test,True)
        with turn_off(net):
            disabled=measure(net,test,True)
        key = name(route,mult)
        folder=work/(("smoke-" if smoke else "")+f"{seed}-{key}")
        folder.mkdir(parents=True,exist_ok=True)
        target=folder/"final.pt"
        pending=target.with_suffix(".pending")
        torch.save({"model":net.state_dict(),"optimizer":optim.state_dict(),"manifest_sha256":file_hash(lock)},pending)
        pending.replace(target)
        results[key]={"native":native,"disabled":disabled,"gradient_timeline":trace,
                      "train_seconds":elapsed,"peak_allocated_bytes":peak,"checkpoint_sha256":file_hash(target)}
    write_json(work/(("smoke-" if smoke else "")+f"ld-warmup-{seed}.json"),
               {"protocol":PROTOCOL,"manifest_sha256":file_hash(lock),"seed":seed,"train_sha256":hashes,
                "steps":n,"gpu":torch.cuda.get_device_name() if not smoke else None,"outcomes":results})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","smoke"))
    p.add_argument("work",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work)
    else:
        run(a.work,a.seed,a.phase=="smoke")
