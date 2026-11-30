#!/usr/bin/env python3
"""Calibrate a fused soft read for frozen weights fit with top-four selection."""

import argparse
from collections import defaultdict
from math import exp
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from audit_kam_natural_data import digest
from kam_adapter_preservation import SEEDS, layers_for, load_registered_model
from kam_live_selector_scale import BATCH, checked_inputs, tokens
from kam_live_token_factorial import GPU, LiveTokenAdapter
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import AdapterStack, HEADS, WIDTH, mixed_precision
from prepare_kam_live_scale import SCORE_WIDTH, TARGETS
from prepare_kam_qasper_sufficiency import read

PROTOCOL="kam-frozen-live-temperature-v1"
FP16_PROTOCOL="kam-frozen-live-temperature-fp16-qkv-v1"
BETAS=(1,2,4,8,16)
CALIBRATION=("hard", *BETAS)
SOURCE=Path(__file__)
STEP=256


def row_audit(query,key,beta):
    steps=torch.arange(511,query.size(-2),512,device=query.device)
    scores=(query[:,:,steps].float()@key.float().transpose(-1,-2))*(query.size(-1)**-.5)
    scores=scores.masked_fill(torch.arange(query.size(-2),device=query.device)>steps[:,None],-torch.inf)
    leaders,indices=scores.topk(5,dim=-1)
    tail=scores.scatter(-1,indices[...,:4],-torch.inf)
    keep=leaders[...,:4]
    gap=leaders[...,3]-leaders[...,4]
    old=torch.logsumexp(tail,dim=-1)-torch.logsumexp(keep,dim=-1)
    new=torch.logsumexp(beta*tail,dim=-1)-torch.logsumexp(beta*keep,dim=-1)
    excess=new-old+(beta-1)*gap
    return {"queries":old.numel(),"max_log_odds_bound_excess":float(excess.max()),
            "mean_log_odds_before":float(old.mean()),"mean_log_odds_after":float(new.mean()),
            "mean_cutoff_gap":float(gap.mean())}


class FusedTemperatureAdapter(LiveTokenAdapter):
    def __init__(self,hidden,seed):
        super().__init__(hidden,"top4-linear",seed)
        self.temperature=None
        self.diagnostic=None
        self.fp16_read=False

    def forward(self,x):
        if self.temperature is None:
            return super().forward(x)
        assert not self.cache_enabled and self.cache is None and self.mask is None
        z=self.down(F.rms_norm(x,(x.shape[-1],)))
        query,key,value=self.qkv(z).chunk(3,-1)
        query=query+self.query_out(self.query_in(z))
        query,key,value=(v.unflatten(-1,(HEADS,WIDTH//HEADS)).transpose(1,2) for v in (query,key,value))
        scale=self.temperature*(query.size(-1)**-.5)
        with torch.autocast(x.device.type,enabled=False):
            projected=(query,key,value)
            packed=tuple(r.half() for r in projected) if self.fp16_read else projected
            if self.diagnostic is not None:
                stats=row_audit(query,key,self.temperature)
                stats["qkv_max_abs_cast_error"]=max(float((a.float()-b.float()).abs().max())
                    for a,b in zip(projected,packed,strict=True))
                self.diagnostic.append(stats)
            readout=F.scaled_dot_product_attention(*packed,is_causal=True,scale=scale).to(query.dtype)
        return x+self.up(self.out(readout.transpose(1,2).reshape_as(z))).to(x.dtype)


class TemperatureStack(AdapterStack):
    def __init__(self,model,seed,fp16_read):
        super().__init__(model,"pretrained")
        self.active=True
        for index in layers_for(model):
            adapter=FusedTemperatureAdapter(model.config.hidden_size,seed+index)
            adapter.fp16_read=fp16_read
            self.modules.append(adapter)
            self.handles.append(model.model.layers[index].register_forward_hook(self.hook(adapter)))
        self.modules.cuda()
        self.modules.eval()

    def use(self,mode,diagnostics=None):
        for mod in self.modules:
            mod.sparse.fill_(mode=="hard")
            mod.temperature=mode if isinstance(mode,int) else None
            mod.diagnostic=diagnostics


def load(data,root,live,wiki,seed,fp16_read):
    lock,spec=checked_inputs(data,root)
    source=wiki/"wikitext-manifest.json"
    chosen=read(source)
    assert chosen["tokenizer_sha256"]==spec["tokenizer_sha256"]
    name=f"{seed}-top4-linear"
    pin=chosen["checkpoint_lock"][name]
    trained=live/f"train-{name}.json"
    artifact=live/f"adapter-{name}-{STEP}.pt"
    assert pin=={"receipt_sha256":digest(trained),"checkpoint_sha256":digest(artifact)}
    torch_record=torch.load(artifact,weights_only=True,map_location="cpu")
    assert (torch_record["identity"]["seed"],torch_record["identity"]["arm"],torch_record["step"])==(seed,"top4-linear",STEP)
    model,_=load_registered_model(root)
    stack=TemperatureStack(model,seed,fp16_read)
    stack.modules.load_state_dict(torch_record["adapter"])
    return model,stack,spec,{"protocol":FP16_PROTOCOL if fp16_read else PROTOCOL,"gpu":GPU,"seed":seed,"checkpoint":pin,"torch":str(torch.__version__),
                              "input_sha256":digest(lock),"wiki_sha256":digest(source),"source_sha256":digest(SOURCE)}


def same_identity(a,b,*,seed=True):
    keys=("protocol","gpu","torch","input_sha256","wiki_sha256","source_sha256")
    if seed:
        keys=(*keys,"seed","checkpoint")
    return all(a[k]==b[k] for k in keys)


def nll(model,hidden,packed):
    return F.cross_entropy(model.lm_head(hidden[:,-TARGETS:]).float().transpose(1,2),
                           packed[:,-TARGETS:],reduction="none")


def prefill(model,packed):
    return model.model(input_ids=packed[:,:-1],use_cache=False).last_hidden_state


def pilot(work,data,root,live,wiki,seed,fp16_read):
    model,stack,spec,identity=load(data,root,live,wiki,seed,fp16_read)
    packed=tokens(data,spec,"validation")[:BATCH].long()
    result={}
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        for w in (4096,SCORE_WIDTH):
            inputs=packed[:,-(w+1):]
            stack.use("soft-explicit")
            reference=nll(model,prefill(model,inputs),inputs)
            stack.use(1)
            observed=nll(model,prefill(model,inputs),inputs)
            delta=(observed-reference).double().cpu().numpy()
            stats=[]
            stack.use(max(BETAS),stats)
            prefill(model,inputs)
            result[str(w)]={"mean_abs_token_delta":float(np.abs(delta).mean()),
                "mean_signed_token_delta":float(delta.mean()),"max_abs_token_delta":float(np.abs(delta).max()),
                "row_odds":stats}
            assert len(stats)==len(stack.modules)==4
    gate=all(q["max_abs_token_delta"]<=.15 and q["mean_abs_token_delta"]<=.01 and
             abs(q["mean_signed_token_delta"])<=.001 and
             max(r["max_log_odds_bound_excess"] for r in q["row_odds"])<=.0001 and
             max(r["qkv_max_abs_cast_error"] for r in q["row_odds"])<=2**-25 for q in result.values())
    write_json(work/"temperature-pilot.json",{"identity":identity,"metrics":result,"gate":gate})
    assert gate,"Fused soft reference or fixed-row odds check failed"


def evaluate(work,data,root,live,wiki,seed,split,fp16_read):
    model,stack,spec,identity=load(data,root,live,wiki,seed,fp16_read)
    audit=read(work/"temperature-pilot.json")
    assert audit["gate"] and same_identity(audit["identity"],identity,seed=False)
    tensor=tokens(data,spec,split)
    topics=spec["partitions"][split]["books"]
    by_window=np.repeat(np.arange(len(topics)),[len(m["starts"]) for m in topics])
    assert len(by_window)==len(tensor)
    modes=CALIBRATION
    selected_lock=None
    if split=="test":
        config=work/"temperature-selection.json"
        selected=read(config)
        assert same_identity(selected["identity"],identity,seed=False)
        validation=work/f"temperature-validation-{seed}.json"
        assert selected["validation_sha256"][validation.stem]==digest(validation)
        modes=tuple(dict.fromkeys(("hard",1,selected["beta"])))
        selected_lock=digest(config)
    scores=defaultdict(list)
    elapsed=defaultdict(list)
    peaks=defaultdict(list)
    events=tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        for mode in modes:
            stack.use(mode)
            prefill(model,tensor[:BATCH].long())
        torch.cuda.synchronize()
        for at in range(0,len(tensor),BATCH):
            packed=tensor[at:at+BATCH].long()
            shift=(at//BATCH+SEEDS.index(seed))%len(modes)
            for mode in modes[shift:]+modes[:shift]:
                stack.use(mode)
                baseline=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                events[0].record()
                hidden=prefill(model,packed)
                events[1].record()
                act=nll(model,hidden,packed).double().sum(dim=-1).tolist()
                peak=torch.cuda.max_memory_allocated()-baseline
                del hidden
                scores[mode].extend(act)
                elapsed[mode].append(events[0].elapsed_time(events[1]))
                peaks[mode].append(peak)
    archive={}
    for mode in modes:
        v=np.asarray(scores[mode])
        assert len(v)==len(by_window) and np.isfinite(v).all()
        archive[str(mode)]={"nll":np.bincount(by_window,weights=v,minlength=len(topics)).tolist(),
            "prefill_ms":elapsed[mode],"peak_extra_bytes":peaks[mode]}
    write_json(work/f"temperature-{split}-{seed}.json",{"identity":identity,"split":split,
        "results":archive,"targets":len(by_window)*TARGETS,"targets_by_book":[len(m["starts"])*TARGETS for m in topics],
        "selected_lock":selected_lock})


def gather(work,split):
    raw={}
    receipts=[]
    for seed in SEEDS:
        path=work/f"temperature-{split}-{seed}.json"
        row=read(path)
        assert row["split"]==split and row["identity"]["seed"]==seed
        assert row["identity"]["protocol"] in (PROTOCOL,FP16_PROTOCOL) and row["identity"]["source_sha256"]==digest(SOURCE)
        assert row["targets"]==sum(row["targets_by_book"])
        if receipts:
            assert same_identity(receipts[0]["identity"],row["identity"],seed=False)
            assert row["targets_by_book"]==receipts[0]["targets_by_book"]
        raw[path.stem]=digest(path)
        receipts.append(row)
    return raw,receipts,np.asarray(receipts[0]["targets_by_book"])


def selection(work):
    raw,receipts,counts=gather(work,"validation")
    vals={str(b):float(np.mean([sum(r["results"][str(b)]["nll"]) for r in receipts])/counts.sum()) for b in CALIBRATION}
    beta=min(BETAS,key=lambda b:(vals[str(b)],b))
    write_json(work/"temperature-selection.json",{"identity":receipts[0]["identity"],"beta":beta,
        "validation_nll":vals,"validation_sha256":raw})


def summarize(work):
    from eval_kam_live_policy_swap import estimate

    config=work/"temperature-selection.json"
    chosen=read(config)
    raw,receipts,counts=gather(work,"test")
    assert all(r["selected_lock"]==digest(config) for r in receipts)
    alive=counts>0
    counts=counts[alive]
    beta=str(chosen["beta"])
    rows={k:np.asarray([r["results"][k]["nll"] for r in receipts])[:,alive] for k in receipts[0]["results"]}
    ppl={k:exp(float(a.mean(axis=0).sum()/counts.sum())) for k,a in rows.items()}
    soft=estimate(rows[beta]-rows["1"],counts,exp_transform=True)
    hard=estimate(rows[beta]-rows["hard"],counts,exp_transform=True)
    denominator=float((rows["1"]-rows["hard"]).mean(axis=0).sum()/counts.sum())
    recovered=float((rows["1"]-rows[beta]).mean(axis=0).sum()/counts.sum())/denominator if denominator>.002 else None
    by={k:np.asarray([r["results"][k]["prefill_ms"] for r in receipts]) for k in rows}
    shrink=1-by[beta]/by["hard"]
    speed=float(np.median(shrink))
    memory={k:max(max(r["results"][k]["peak_extra_bytes"]) for r in receipts) for k in rows}
    stages=(config,work/"temperature-pilot.json")
    raw.update(chosen["validation_sha256"])
    raw.update({p.stem:digest(p) for p in stages})
    return {"protocol":chosen["identity"]["protocol"],"books":len(counts),"scored_tokens":int(counts.sum()),"selected_beta":chosen["beta"],
        "ppl":ppl,"soft_reference_gain":soft,"against_hard":hard,"nll_gap_recovered_fraction":recovered,
        "prefill_median_ms":{k:float(np.median(v)) for k,v in by.items()},"paired_median_prefill_saving":speed,
        "prefill_p95_ms":{k:float(np.quantile(v,.95)) for k,v in by.items()},"highest_incremental_allocated_bytes":memory,
        "gate":recovered is not None and recovered>=.5 and soft["paired95"][1]<0 and hard["paired95"][1]<=.01 and speed>=.05,
        "raw_sha256":raw}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="phase",required=True)
    for phase in ("pilot","validation","test","selection","summary"):
        c=commands.add_parser(phase)
        c.add_argument("work",type=Path)
        if phase in ("pilot","validation","test"):
            for field in ("data","root","live","wiki"):
                c.add_argument(field,type=Path)
            c.add_argument("seed",type=int,choices=SEEDS)
            c.add_argument("--fp16-qkv",action="store_true")
        if phase=="summary":
            c.add_argument("output",type=Path)
    a=p.parse_args()
    if a.phase=="pilot":
        pilot(a.work,a.data,a.root,a.live,a.wiki,a.seed,a.fp16_qkv)
    elif a.phase in ("validation","test"):
        evaluate(a.work,a.data,a.root,a.live,a.wiki,a.seed,a.phase,a.fp16_qkv)
    elif a.phase=="selection":
        selection(a.work)
    else:
        write_json(a.output,summarize(a.work))
