#!/usr/bin/env python3
"""Train absolute, translated, and rotary positional controls at matched exposure."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from kam.data.markov_induction import episodes,posterior_predictive
from kam.transformer import positional_controls
from kam.transformer.layers import SinusoidalPosition
from kam.transformer.positional_controls import RotaryCausalAttention,TranslatedSinusoid
from kam_learning_dynamics_markov import BATCH,STATES,WIDTH,construct,hash_file,make_batch,optimizer,save,synchronize
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL="kam-ld04-relative-position-fit-v1"
SEEDS=(573101,573127,573143)
EVAL_SEED=573181
WIDTHS=(64,128,192,256)
ARMS=("T0","K1")
POSITIONS=("absolute","jitter","rotary")
AGES=(0,1,16,64,256,1024,2048,4096,8192)
PRIMARY=4096
N=256
PRIOR=np.full((STATES,STATES),.5)


def make_model(seed,arm,position,device):
    m=construct(seed,arm,device)
    initial=[p.numel() for p in m.parameters()]
    if position=="absolute":
        m.position=SinusoidalPosition(max(WIDTHS),m.config.d_model).to(device)
    elif position=="jitter":
        m.position=TranslatedSinusoid(m.config.d_model).to(device)
    else:
        assert position=="rotary"
        m.position=nn.Identity()
        for block in m.blocks:
            block.attn=RotaryCausalAttention(block.attn).to(device)
    assert [p.numel() for p in m.parameters()]==initial
    return m


def set_offset(m,name,offset):
    if name=="jitter":
        m.position.offset=offset
    elif name=="rotary":
        for block in m.blocks:
            block.attn.offset=offset
    elif offset!=0:
        m.position=TranslatedSinusoid(m.config.d_model).to(next(m.parameters()).device)
        m.position.offset=offset
    elif not isinstance(m.position,SinusoidalPosition):
        m.position=SinusoidalPosition(max(WIDTHS),m.config.d_model).to(next(m.parameters()).device)


def material(split):
    draw=episodes(split=split,seed=EVAL_SEED,batch=0,rows=N,states=STATES,width=max(WIDTHS),concentration=.5)
    return draw,posterior_predictive(draw.symbols[:,:-1],PRIOR)


def freeze(work):
    pins={split:list(material(split)[0].matrix_ids()) for split in ("validation","test")}
    assert len(set(sum(pins.values(),[])))==2*N
    source=Path(__file__)
    write_json(work/"ld-relative-manifest.json",{"protocol":PROTOCOL,"source_sha256":hash_file(source),
               "positional_source_sha256":hash_file(Path(positional_controls.__file__)),
               "weights":ARMS,"position_types":POSITIONS,"seeds":SEEDS,"ages":AGES,
               "primary_at":PRIMARY,"common_target_count":AGES[-1]*BATCH*WIDTH,
               "matrix_sha256":pins,"test_widths":WIDTHS,"primary_delta_nats":.02,
               "max_64_regression_nats":.01})


def probabilities(m,x):
    result=[]
    for item in x.split(128):
        result.append(m(item)[:,-1].double().log_softmax(-1).cpu().numpy())
    return np.concatenate(result)


def comparisons(model,name,material,sizes,shift=False):
    data,p=material
    device=next(model.parameters()).device
    table={}
    with torch.inference_mode():
        model.eval()
        for width in sizes:
            t=torch.as_tensor(data.symbols[:,:width],device=device)
            q=p[:,width-1]
            set_offset(model,name,0)
            native=probabilities(model,t)
            cell={"oracle_kl":(q*(np.log(q)-native)).sum(-1).tolist(),
                  "accuracy":float((native.argmax(-1)==data.symbols[:,width]).mean())}
            if shift:
                set_offset(model,name,128)
                off=probabilities(model,t)
                cell["offset128_kl"]=(q*(np.log(q)-off)).sum(-1).tolist()
                cell["offset128_predictive_kl_from_native"]=(np.exp(native)*(native-off)).sum(-1).tolist()
                cell["offset128_max_absolute_log_prob"]=float(np.abs(native-off).max())
            table[str(width)]=cell
    return table


def numeric_pilot(seed,device):
    n=make_model(seed,"T0","absolute",device)
    j=make_model(seed,"T0","jitter",device)
    r=make_model(seed,"T0","rotary",device)
    inputs,_=make_batch(seed,0,device)
    t=inputs[:2,:-1]
    with torch.no_grad():
        a,b=n(t),j(t)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        plain=r(t)
        set_offset(r,"rotary",128)
        shift=r(t)
        err=float((plain-shift).abs().max())
        assert err<=2e-5,err
    return {"zero_jitter_score_exact":True,"rotary_offset_logits_max":err}


def run(work,seed):
    lock=work/"ld-relative-manifest.json"
    manifest=read(lock)
    assert manifest["protocol"]==PROTOCOL and manifest["source_sha256"]==hash_file(Path(__file__))
    assert manifest["positional_source_sha256"]==hash_file(Path(positional_controls.__file__))
    device=torch.device("cuda")
    pilot=numeric_pilot(seed,device)
    data={s:material(s) for s in ("validation","test")}
    assert all(list(v[0].matrix_ids())==manifest["matrix_sha256"][k] for k,v in data.items())
    forbidden=set(sum(manifest["matrix_sha256"].values(),[]))
    all_runs={}
    for arm,position in product(ARMS,POSITIONS):
        label=f"{arm}-{position}"
        table=work/"snapshots"/f"{seed}-{label}"
        table.mkdir(parents=True,exist_ok=True)
        model=make_model(seed,arm,position,device)
        adam=optimizer(model,device)
        token_hash=sha256()
        banks=set()
        rng=np.random.default_rng(seed+91_591)
        positions_hash=sha256()
        rows={}
        model_time,label_time=0.,0.
        torch.cuda.reset_peak_memory_stats()
        for step in range(AGES[-1]+1):
            if step:
                x,sample=make_batch(seed,step-1,device)
                ids=set(sample.matrix_ids())
                assert len(ids)==BATCH and not ids & (banks|forbidden)
                banks.update(ids)
                token_hash.update(sample.symbols.astype("<i8",copy=False).tobytes())
                begin=perf_counter()
                teacher=torch.as_tensor(posterior_predictive(sample.symbols[:,:-1],PRIOR),device=device,dtype=torch.float32)
                if position=="jitter":
                    phase=rng.integers(-128,129,size=(BATCH,1),dtype=np.int64)
                    positions_hash.update(phase.astype("<i8",copy=False).tobytes())
                    set_offset(model,position,torch.as_tensor(phase,device=device))
                else:
                    set_offset(model,position,0)
                synchronize(device)
                label_time+=perf_counter()-begin
                begin=perf_counter()
                model.train()
                adam.zero_grad(set_to_none=True)
                pred=model(x[:,:-1]).log_softmax(-1)
                loss=-(teacher*pred).sum(dim=-1).mean()
                loss.backward()
                adam.step()
                synchronize(device)
                model_time+=perf_counter()-begin
            if step in AGES:
                val=comparisons(model,position,data["validation"],WIDTHS)
                point={"mean_validation_kl":{k:float(np.mean(v["oracle_kl"])) for k,v in val.items()},
                       "snapshot_sha256":save(table,f"{step}.pt",model,adam,step)}
                if step in (PRIMARY,AGES[-1]):
                    point["test"]=comparisons(model,position,data["test"],WIDTHS,shift=True)
                rows[str(step)]=point
        peak=torch.cuda.max_memory_allocated()
        all_runs[label]={"trace":rows,"token_sha256":token_hash.hexdigest(),
                         "translated_phase_sha256":positions_hash.hexdigest() if position=="jitter" else None,
                         "seconds_model":model_time,"seconds_construction":label_time,"peak_bytes":peak,
                         "parameters":sum(p.numel() for p in model.parameters())}
        print(seed,label,model_time,label_time,flush=True)
    assert len({v["token_sha256"] for v in all_runs.values()})==1
    assert all_runs["T0-jitter"]["translated_phase_sha256"]==all_runs["K1-jitter"]["translated_phase_sha256"]
    write_json(work/f"ld-relative-{seed}.json",{"protocol":PROTOCOL,"manifest_sha256":hash_file(lock),
               "source_sha256":manifest["source_sha256"],"seed":seed,"gpu":torch.cuda.get_device_name(),
               "torch":str(torch.__version__),"numpy":np.__version__,"pilot":pilot,"outcomes":all_runs})


def report(work,output):
    manifest=work/"ld-relative-manifest.json"
    plan=read(manifest)
    assert plan["source_sha256"]==hash_file(Path(__file__)) and plan["protocol"]==PROTOCOL
    raw={manifest.stem:hash_file(manifest)}
    grouped=[]
    for seed in SEEDS:
        path=work/f"ld-relative-{seed}.json"
        r=read(path)
        assert r["seed"]==seed and r["manifest_sha256"]==hash_file(manifest)
        assert r["source_sha256"]==plan["source_sha256"] and r["protocol"]==PROTOCOL
        assert len({x["token_sha256"] for x in r["outcomes"].values()})==1
        grouped.append(r)
        raw[path.stem]=hash_file(path)
    assert len({(r["gpu"],r["torch"],r["numpy"]) for r in grouped})==1
    rng=np.random.default_rng(EVAL_SEED)
    draw=rng.integers(N,size=(10000,N))

    def score(q):
        assert q.shape==(3,N) and np.isfinite(q).all()
        return {"mean":float(q.mean()),"by_seed":q.mean(axis=1).tolist(),
                "paired95":np.quantile(q.mean(axis=0)[draw].mean(axis=1),(.025,.975)).tolist()}

    table={}
    for arm,w,checkpoint in product(ARMS,map(str,WIDTHS),map(str,(PRIMARY,AGES[-1]))):
        cases={p:[r["outcomes"][f"{arm}-{p}"]["trace"][checkpoint]["test"][w] for r in grouped] for p in POSITIONS}
        baseline=np.stack([v["oracle_kl"] for v in cases["absolute"]])
        cells={}
        for p,d in cases.items():
            x=np.stack([r["oracle_kl"] for r in d])
            z=np.stack([r["offset128_kl"] for r in d])
            cells[p]={"oracle_kl":score(x),"delta_from_absolute":score(x-baseline),
                      "delta_under_offset128":score(z-x)}
        table.setdefault(arm,{}).setdefault(checkpoint,{})[w]=cells
    gates={}
    for arm,p in product(ARMS,POSITIONS[1:]):
        good=table[arm][str(PRIMARY)]["128"][p]["delta_from_absolute"]
        short=table[arm][str(PRIMARY)]["64"][p]["delta_from_absolute"]
        gates[f"{arm}-{p}"]= (good["mean"]<=-.02 and good["paired95"][1]<0
                              and sum(x<0 for x in good["by_seed"])>=2 and short["paired95"][1]<=.01)
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"results":table,"gates":gates,
                       "profiles":[{"seed":r["seed"],"pilot":r["pilot"],"stats":{
                           name:{k:x[k] for k in ("seconds_model","seconds_construction","peak_bytes","parameters")}
                           for name,x in r["outcomes"].items()}} for r in grouped]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","pilot","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    torch.set_float32_matmul_precision("highest")
    if a.phase=="freeze":
        freeze(a.work)
    elif a.phase=="pilot":
        torch.set_num_threads(1)
        print(numeric_pilot(a.seed,torch.device("cpu")))
    elif a.phase=="run":
        torch.use_deterministic_algorithms(True)
        run(a.work,a.seed)
    else:
        assert a.output
        report(a.work,a.output)
