#!/usr/bin/env python3
"""Test early gradient access at matched exposure and identical starting predictions."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
from math import atanh
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from kam.data.markov_induction import episodes, posterior_predictive
from kam_learning_dynamics_markov import (
    BATCH, STATES, WIDTH, construct, exact_trace, hash_file, make_batch, optimization_step,
    optimizer, save, synchronize,
    __file__ as parent_runner,
)
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld07-centered-open-memory-gate-v1"
OPTIONS = ("decoder","zero","open","centered")
SEEDS = (571011,571033,571063)
AGES = (0,1,2,4,8,16,32,64,128,256,512,768,1024,2048,3072,4096)
GATE = .10
EPISODES = 384
HOLDOUT_SEED = 571109
PRIMARY_AT = 1024
STEPS = AGES[-1]


class CenteredMemory(nn.Module):
    """Subtract the frozen initial expert read without detaching the shared input."""

    def __init__(self, original):
        super().__init__()
        self.live = original
        self.reference = deepcopy(original).requires_grad_(False)

    @property
    def active_parameters_per_token(self):
        return self.live.active_parameters_per_token + self.reference.active_parameters_per_token

    def forward(self, x, return_diagnostics=False):
        use = self.live.route(x,return_diagnostics=return_diagnostics)
        ref = self.reference.route(x,return_diagnostics=False)
        live = self.live.retrieve(x,use)
        initial = self.reference.retrieve(x,ref)
        update = self.live.gate(live-initial).reshape_as(x)
        return (update,use.diagnostics) if return_diagnostics else update


def variant(seed, option, device):
    model = construct(seed,"T0" if option=="decoder" else "K1",device)
    if option in ("open","centered"):
        for memory in model.memory_layers:
            with torch.no_grad():
                memory.gate.logit.fill_(atanh(GATE))
        if option=="centered":
            model.memory_layers = nn.ModuleList(CenteredMemory(m) for m in model.memory_layers)
    return model


def panel(split, i, width):
    out = episodes(split=split, seed=HOLDOUT_SEED, batch=i, rows=EPISODES, states=STATES,
                   width=width, concentration=.5)
    return out,posterior_predictive(out.symbols[:,:-1],np.full((STATES,STATES),.5))


def freeze(work):
    data = {s:list(panel(s,i,128)[0].matrix_ids()) for i,s in enumerate(("validation","test"))}
    assert len(set(sum(data.values(),[]))) == 2*EPISODES
    write_json(work/"ld-gate-manifest.json",{"protocol":PROTOCOL,"source_sha256":hash_file(Path(__file__)),
               "parent_runner_sha256":hash_file(Path(parent_runner)),
               "seeds":SEEDS,"options":OPTIONS,"ages":AGES,"initial_actual_gate":GATE,
               "heldout_seed":HOLDOUT_SEED,"matrix_sha256":data,"primary_age":PRIMARY_AT})


def live_memory(model):
    return [m.live if isinstance(m,CenteredMemory) else m for m in model.memory_layers]


def step_grad(model):
    out=[]
    for memory in live_memory(model):
        key,values=memory.keys,memory.experts.values
        out.append({"gate_grad":float(memory.gate.logit.grad),"key_l2":float(key.grad.norm()),
                    "expert_l2":float(values.grad.norm()),
                    "expert_rows_with_loss_grad":int((values.grad.abs().sum(dim=-1)>0).sum()),
                    "key_rows_with_loss_grad":int((key.grad.abs().sum(dim=-1)>0).sum())})
    return out


def parameters(model):
    return {"total":sum(p.numel() for p in model.parameters()),"trainable":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "active_budget":model.active_parameters_per_token}


def quick_check(seed, device):
    inputs,_=make_batch(seed,0,device)
    model={k:variant(seed,k,device) for k in OPTIONS}
    with torch.no_grad():
        initial={k:m(inputs[:,:-1]) for k,m in model.items()}
    assert torch.equal(initial["decoder"],initial["zero"]) and torch.equal(initial["zero"],initial["centered"])
    assert (initial["zero"] - initial["open"]).abs().max() > 0
    records={}
    for k,m in model.items():
        opt=optimizer(m,device)
        loss=optimization_step(m,opt,inputs)
        records[k]={"loss":float(loss.detach()),"parameters":parameters(m),"grads":step_grad(m)}
    assert all(g["expert_l2"] == g["key_l2"] == 0 for g in records["zero"]["grads"])
    assert all(g["expert_l2"] > 0 and g["key_l2"] > 0 for g in records["open"]["grads"])
    assert all(g["expert_l2"] > 0 and g["key_l2"] > 0 and g["gate_grad"] == 0 for g in records["centered"]["grads"])
    assert all(p.grad is None for m in model["centered"].memory_layers for p in m.reference.parameters())
    for raw,new in zip(model["zero"].blocks.parameters(),model["centered"].blocks.parameters(),strict=True):
        torch.testing.assert_close(raw.grad,new.grad,rtol=0,atol=2e-8)
    return records


def score(model, corpus, device):
    data,p=corpus
    with torch.inference_mode():
        model.eval()
        logits=model(torch.as_tensor(data.symbols[:,:-1],device=device))
        logp=logits[:,[63,127]].log_softmax(-1).double().cpu().numpy()
    gold=data.symbols[:,[64,128]]
    result={}
    for j,w in enumerate((64,128)):
        truth=p[:,w-1]
        difference=(truth*(np.log(truth)-logp[:,j])).sum(axis=1)
        losses=-logp[np.arange(len(gold)),j,gold[:,j]]
        result[str(w)]={"oracle_kl":difference.tolist(),"sampled_nll":float(losses.mean()),
                        "accuracy":float((logp[:,j].argmax(axis=-1)==gold[:,j]).mean())}
    return result


def run(work, seed, device):
    lock=work/"ld-gate-manifest.json"
    plan=read(lock)
    assert plan["source_sha256"] == hash_file(Path(__file__)) and plan["protocol"]==PROTOCOL
    assert plan["parent_runner_sha256"]==hash_file(Path(parent_runner))
    pilot=quick_check(seed,device)
    corpus={s:panel(s,i,128) for i,s in enumerate(("validation","test"))}
    assert all(list(v[0].matrix_ids()) == plan["matrix_sha256"][s] for s,v in corpus.items())
    eval_ids={h for v in corpus.values() for h in v[0].matrix_ids()}
    output={}
    for option in OPTIONS:
        model=variant(seed,option,device)
        init=exact_trace(model)
        opt=optimizer(model,device)
        wd=work/"snapshots"/f"{seed}-{option}"
        wd.mkdir(parents=True,exist_ok=True)
        fit_data=set()
        ordered_exposure=sha256()
        seconds=0.
        trace={}
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for step in range(STEPS+1):
            check=step in AGES
            grads=None
            if step:
                inputs,draw=make_batch(seed,step-1,device)
                new=set(draw.matrix_ids())
                assert not new & (fit_data|eval_ids) and len(new)==BATCH
                fit_data.update(new)
                ordered_exposure.update(draw.symbols.astype("<i8",copy=False).tobytes())
                synchronize(device)
                start=perf_counter()
                loss=optimization_step(model,opt,inputs)
                synchronize(device)
                seconds+=perf_counter()-start
                if check:
                    grads=step_grad(model)
                start=perf_counter()
                opt.step()
                synchronize(device)
                seconds+=perf_counter()-start
            if check:
                read_val=score(model,corpus["validation"],device)
                entry={"validation_gap":{k:float(np.mean(v["oracle_kl"])) for k,v in read_val.items()},
                       "gates":[float(m.gate.scale.detach()) for m in live_memory(model)],
                       "gradients":grads,"seconds":seconds,
                       "snapshot_sha256":save(wd,f"{step}.pt",model,opt,step),
                       "fit_loss":float(loss.detach()) if step else None}
                if step in (PRIMARY_AT,STEPS):
                    entry["test"]=score(model,corpus["test"],device)
                trace[str(step)]=entry
        output[option]={"architecture":parameters(model),"initial_state":init,"train_seconds":seconds,
                        "peak_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                        "fit_matrix_digest":sha256("".join(sorted(fit_data)).encode()).hexdigest(),
                        "ordered_exposure_sha256":ordered_exposure.hexdigest(),
                        "trace":trace}
        print(seed,option,seconds,flush=True)
    for field in ("fit_matrix_digest","ordered_exposure_sha256"):
        assert len({v[field] for v in output.values()})==1
    write_json(work/f"ld-gate-{seed}.json",{"protocol":PROTOCOL,"source_sha256":plan["source_sha256"],
               "manifest_sha256":hash_file(lock),"seed":seed,"pilot":pilot,"outcomes":output,
               "gpu":torch.cuda.get_device_name() if device.type=="cuda" else None,"torch":str(torch.__version__)})


def report(work, output):
    manifest=work/"ld-gate-manifest.json"
    spec=read(manifest)
    assert spec["source_sha256"]==hash_file(Path(__file__))
    rows=[]
    signed={manifest.stem:hash_file(manifest)}
    for seed in SEEDS:
        path=work/f"ld-gate-{seed}.json"
        r=read(path)
        assert r["seed"]==seed and r["manifest_sha256"]==hash_file(manifest)
        assert r["source_sha256"]==spec["source_sha256"] and r["protocol"]==PROTOCOL
        for field in ("fit_matrix_digest","ordered_exposure_sha256"):
            assert len({a[field] for a in r["outcomes"].values()})==1
        assert set(r["outcomes"])==set(OPTIONS)
        signed[path.stem]=hash_file(path)
        rows.append(r)
    assert len({(r["gpu"],r["torch"]) for r in rows})==1
    draws=np.random.default_rng(HOLDOUT_SEED).integers(EPISODES,size=(10000,EPISODES))
    results={}
    for step,width in product(map(str,(PRIMARY_AT,STEPS)), ("64","128")):
        tables=[{k:v["trace"][step]["test"][width] for k,v in r["outcomes"].items()} for r in rows]
        arrays={option:np.stack([v[option]["oracle_kl"] for v in tables]) for option in OPTIONS}
        stats={}
        for option,collection in arrays.items():
            x=collection-arrays["zero"]
            d=x.mean(axis=0)
            stats[option]={"kl_mean":float(collection.mean()),"diff_from_zero":float(d.mean()),
                           "paired95":np.quantile(d[draws].mean(axis=1),(.025,.975)).tolist(),
                           "paired_seed_diffs":x.mean(axis=1).tolist(),
                           "avg_accuracy":float(np.mean([v[option]["accuracy"] for v in tables])),
                           "sampled_nll":float(np.mean([v[option]["sampled_nll"] for v in tables]))}
        results.setdefault(step,{})[width]=stats
    p=results[str(PRIMARY_AT)]["64"]["centered"]
    go=p["diff_from_zero"]<=-.01 and p["paired95"][1]<0 and sum(x<0 for x in p["paired_seed_diffs"])>=2
    write_json(output,{"protocol":PROTOCOL,"primary_gate":go,"raw_sha256":signed,
                       "paired_seeds":SEEDS,"heldout":results,
                       "profiles":[{k:{**{q:v[q] for q in ("architecture","train_seconds","peak_bytes")},
                                       "first_gradients":r["pilot"][k]["grads"],
                                       "final_gate":v["trace"][str(STEPS)]["gates"]}
                                    for k,v in r["outcomes"].items()} for r in rows]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","check","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    if a.device=="cpu":
        torch.set_num_threads(1)
    if a.phase=="freeze":
        freeze(a.work)
    elif a.phase=="check":
        print(quick_check(a.seed,torch.device(a.device)))
    elif a.phase=="run":
        run(a.work,a.seed,torch.device(a.device))
    else:
        assert a.output
        report(a.work,a.output)
