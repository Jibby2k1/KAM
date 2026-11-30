#!/usr/bin/env python3
"""Test complete answer-slot counterbalancing in the frozen Mathlib clock router."""

import argparse
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_mathlib_clock_routing import (
    CLOCKS, EXPLANATION, ROUTE_LABELS, RUNS, SURFACES, DEVICE, encode, request, strict_choices,
)
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-mathlib-balanced-clock-routing-v1"
PERMUTATIONS = tuple(permutations(range(3)))
LAYOUTS = tuple(product(SURFACES,CLOCKS,PERMUTATIONS))
POLICIES = {"outer-reversal":(0,5),"balanced-cycle":(0,3,4),"reverse-cycle":(1,2,5),"all-six":tuple(range(6))}
BATCH = 12


def freeze(source,prior,work,model):
    from prepare_kam_long_sparse import load_locked_tokenizer

    raw = source/"mathlib-clock-inputs.json"
    archive = source/"mathlib-clock-manifest.json"
    manifest = prior/"clock-routing-manifest.json"
    summary = prior/"clock-routing-summary.json"
    plan, outcomes = read(manifest),read(summary)
    maps = {r["id"]:r for r in read(raw)}
    assert digest(raw)==read(archive)["input_sha256"]
    assert digest(archive)==plan["archival_manifest_sha256"]
    assert outcomes["raw_sha256"][manifest.stem]==digest(manifest)
    codec,tok = load_locked_tokenizer(model)
    assert plan["tokenizer_sha256"]==digest(tok)
    rows = []
    for pin in plan["cases"]:
        case=maps[pin["id"]]
        tokens=[]
        for surface,clock,perm in LAYOUTS:
            wording, expression, note = request(case,pin["wording_family"],clock,surface)
            ticket=(f"Address: {case['module']}.{case['name']}\n"
                    f"Operative request: {wording}\nAs-of expression: {expression}\nTicket note: {note}")
            menu="\n".join(f"{label}. {EXPLANATION[CLOCKS[value]]}"
                           for label,value in zip(ROUTE_LABELS,perm,strict=True))
            prompt=("Classify the visibility clock in the operative request. The as-of expression can refer to "
                    "another clock to describe an instant. Ignore the ticket note. Respond with one option letter.\n\n"
                    f"{ticket}\n\n{menu}\n\nChoice:")
            tokens.append(encode(codec,prompt))
        rows.append({"id":pin["id"],"tokens":tokens})
    for arm in ("balanced-cycle","reverse-cycle"):
        assert all(sorted(PERMUTATIONS[i][slot] for i in POLICIES[arm])==list(range(3)) for slot in range(3))
    assert [r["id"] for r in rows]==[r["id"] for r in plan["cases"]]
    output=work/"clock-rotation-tokens.json"
    write_json(output,rows)
    write_json(work/"clock-rotation-manifest.json",{"protocol":PROTOCOL,"input_sha256":digest(output),
        "prior_manifest_sha256":digest(manifest),"prior_summary_sha256":digest(summary),
        "tokenizer_sha256":digest(tok),"source_sha256":digest(Path(__file__)),
        "cases":plan["cases"],"layout":LAYOUTS,
        "max_input_tokens":max(len(s) for r in rows for s in r["tokens"])})


def run(work,root,checkpoints,index):
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import next_logits,pad

    assert torch.cuda.get_device_name()==DEVICE
    lock=work/"clock-rotation-manifest.json"
    token=work/"clock-rotation-tokens.json"
    spec=read(lock)
    assert spec["protocol"]==PROTOCOL and spec["input_sha256"]==digest(token)
    assert spec["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert spec["source_sha256"]==digest(Path(__file__))
    assert tuple((mode,clock,tuple(order)) for mode,clock,order in spec["layout"])==LAYOUTS
    rows=read(token)
    assert [r["id"] for r in rows]==[r["id"] for r in spec["cases"]]
    seed,recipe,arm=RUNS[index]
    model,tok,stack,info=load_checkpoint(root,seed,recipe,arm)
    if arm!="pretrained":
        pins=read(checkpoints/"wikitext-manifest.json")["checkpoint_lock"]
        assert info["adapter_sha256"]==pins[f"{seed}-{arm}"]["checkpoint_sha256"]
    positions=[tok.encode(label,add_special_tokens=False) for label in ROUTE_LABELS]
    assert len({tuple(r) for r in positions})==3 and all(len(r)==1 for r in positions)
    basis=model.lm_head.weight.detach().index_select(0,torch.tensor([n[0] for n in positions],device="cuda"))
    ledger=sorted(((i,j,x) for i,row in enumerate(rows) for j,x in enumerate(row["tokens"])),
                  key=lambda r:(len(r[-1]),r[0],r[1]))
    results=np.empty((len(rows),len(LAYOUTS),3))
    timing=[]
    for at in range(0,len(ledger),BATCH):
        active=ledger[at:at+BATCH]
        data,mask=pad([r[-1] for r in active],tok.pad_token_id)
        if at==0:
            next_logits(model,stack,data,mask,projection=basis)
        torch.cuda.synchronize()
        started=perf_counter()
        out,_=next_logits(model,stack,data,mask,projection=basis)
        values=out.tolist()
        timing.append({"s":perf_counter()-started,"n":len(active),"width":data.size(1)})
        for (i,j,_),v in zip(active,values,strict=True):
            results[i,j]=v
    assert np.isfinite(results).all()
    write_json(work/f"clock-rotation-reader-{index}.json",{"protocol":PROTOCOL,"index":index,"seed":seed,"arm":arm,
        "gpu":DEVICE,"tokens_manifest_sha256":digest(lock),"source_sha256":digest(Path(__file__)),
        "adapter_sha256":info["adapter_sha256"],"timing":timing,
        "records":[{"id":r["id"],"logits":v.tolist()} for r,v in zip(rows,results,strict=True)]})


def summarize(work,prior,output):
    lock=work/"clock-rotation-manifest.json"
    spec=read(lock)
    frozen=prior/"clock-routing-summary.json"
    original=read(frozen)
    assert spec["prior_summary_sha256"]==digest(frozen) and spec["source_sha256"]==digest(Path(__file__))
    assert spec["prior_manifest_sha256"]==digest(prior/"clock-routing-manifest.json")
    cases=spec["cases"]
    n=len(cases)
    gold=np.asarray([r["targets"] for r in cases]).reshape(n,2,3)
    routes=np.asarray([r["route_to_edition"] for r in cases]).reshape(n,2,3,3)
    receipts={lock.stem:digest(lock)}
    outcomes=defaultdict(lambda:defaultdict(list))
    label_rates=defaultdict(lambda:defaultdict(list))
    older_consistency=defaultdict(list)
    timing=defaultdict(list)
    position_bias=defaultdict(list)
    for index,(seed,_,arm) in enumerate(RUNS):
        path=work/f"clock-rotation-reader-{index}.json"
        new=read(path)
        assert (new["protocol"],new["index"],new["seed"],new["arm"],new["gpu"])==(PROTOCOL,index,seed,arm,DEVICE)
        assert new["tokens_manifest_sha256"]==digest(lock) and new["source_sha256"]==spec["source_sha256"]
        prev=prior/f"clock-routing-reader-{index}.json"
        assert original["raw_sha256"][prev.stem]==digest(prev)
        old=read(prev)
        assert [r["id"] for r in new["records"]]==[r["id"] for r in old["records"]]==[r["id"] for r in cases]
        assert new["adapter_sha256"]==old["adapter_sha256"]
        receipts[path.stem]=digest(path)
        positional=np.asarray([r["logits"] for r in new["records"]]).reshape(n,2,3,6,3)
        position_bias[arm].append((positional-positional.mean(axis=-1,keepdims=True)).mean(axis=(0,2,3)).tolist())
        aligned=np.stack([positional[:,:,:,j,np.argsort(order)] for j,order in enumerate(PERMUTATIONS)],axis=3)
        prev_direct=np.asarray([r["direct"] for r in old["records"]]).reshape(n,2,3,2,17).mean(axis=3)
        outcomes[arm]["direct"].append(strict_choices(prev_direct)==gold)
        prev_route=np.asarray([r["route"] for r in old["records"]]).reshape(n,2,3,2,3).mean(axis=3)
        old_categories=strict_choices(prev_route)
        for method,indices in POLICIES.items():
            categories=strict_choices(aligned[:,:,:,indices,:].mean(axis=3))
            if method=="outer-reversal":
                older_consistency[arm].append(float((categories==old_categories).mean()))
            label_rates[arm][method].append(np.stack([(categories==v).mean(axis=0) for v in range(-1,3)]))
            answered=np.take_along_axis(routes,categories.clip(min=0)[...,None],axis=-1)[...,0]
            outcomes[arm][method].append((categories>=0)&(answered==gold))
        scored=sum(r["n"] for r in new["timing"])
        assert scored==n*len(LAYOUTS)
        timing[arm].append(1000*sum(r["s"] for r in new["timing"])/scored)
    draws=np.random.default_rng(764932).integers(n,size=(15000,n))
    result={}
    gates={}
    for arm,controls in outcomes.items():
        result[arm]={}
        for mode,units in controls.items():
            data=np.stack(units)
            result[arm][mode]={}
            for i,surface in enumerate(SURFACES):
                direct=np.stack(controls["direct"])[:,:,i,:2].all(axis=-1)
                grouped=data[:,:,i,:2].all(axis=-1)
                relative=(grouped.astype(float)-direct).mean(axis=0)
                rng=relative[draws].mean(axis=1)
                result[arm][mode][surface]={"commit":float(data[:,:,i,0].mean()),
                    "publication":float(data[:,:,i,1].mean()),"both_clocks":float(grouped.mean()),
                    "ambiguity":float(data[:,:,i,2].mean()),"edition_pair_gain_vs_direct":float(relative.mean()),
                    "edition_pair_ci95_vs_direct":np.quantile(rng,[.025,.975]).tolist()}
        for method in POLICIES:
            gates[f"{arm}:{method}"]=all(
                s["ambiguity"]>=.60 and s["edition_pair_gain_vs_direct"]>=.20 and s["edition_pair_ci95_vs_direct"][0]>0
                for s in result[arm][method].values())
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":receipts,"parent_sha256":digest(frozen),
        "n":n,"estimate":result,"gate_by_arm":gates,"gpu_ms_per_prompt":dict(timing),
        "two_order_original_replay_agreement":dict(older_consistency),
        "slot_over_center_mean":{k:np.mean(v,axis=0).tolist() for k,v in position_bias.items()},
        "classification_distribution":{a:{m:np.mean(y,axis=0).tolist() for m,y in b.items()}
                                        for a,b in label_rates.items()}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    stages=parser.add_subparsers(dest="phase",required=True)
    for mode,fields in (("freeze",("source","prior","work","model")),("run",("work","model","checkpoints")),
                        ("summary",("work","prior","output"))):
        sub=stages.add_parser(mode)
        for name in fields:
            sub.add_argument(name,type=Path)
        if mode=="run":
            sub.add_argument("--index",required=True,type=int,choices=range(len(RUNS)))
    a=parser.parse_args()
    if a.phase=="freeze":
        freeze(a.source,a.prior,a.work,a.model)
    elif a.phase=="run":
        run(a.work,a.model,a.checkpoints,a.index)
    else:
        summarize(a.work,a.prior,a.output)
