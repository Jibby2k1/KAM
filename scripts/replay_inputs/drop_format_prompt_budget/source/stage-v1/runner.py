"""Score one greedy E153 trace per wording after matched worst-width timing admission."""
from argparse import ArgumentParser
from gc import collect
import importlib.metadata as packages
import json
from pathlib import Path
import re
from random import Random
from time import monotonic

from common import ROOT,batch_order,encode_panel,ident,models,plan,read,sha,write

NEVER_NUMERIC=re.compile(r"(?!)")


class BudgetStop(RuntimeError):
    pass


def config_eos(model):
    spec=model.generation_config.eos_token_id
    out=[spec] if type(spec) is int else list(spec)
    assert out and all(type(i) is int and i>=0 for i in out) and len(set(out))==len(out)
    return out


def greedy(torch,pad,next_logits,model,stack,tok,rows,cap,force=False):
    x,mask=pad(rows,tok.pad_token_id)
    paths=[[] for _ in rows]
    first_eos=[None for _ in rows]
    stop=set() if force else set(config_eos(model))
    stack.reset()
    try:
        logits,cache=next_logits(model,stack,x,mask,use_cache=True)
        for step in range(1,cap+1):
            tokens=logits.argmax(-1).tolist()
            for j,token in enumerate(tokens):
                if first_eos[j] is None:
                    if token in stop:
                        first_eos[j]={"step":step,"token_id":token}
                    else:
                        paths[j].append(token)
            if all(x is not None for x in first_eos) or step==cap:
                break
            nt=torch.tensor(tokens,device=x.device).unsqueeze(1)
            mask=torch.cat((mask,torch.ones_like(nt,dtype=torch.bool)),dim=1)
            logits,cache=next_logits(model,stack,nt,mask,cache,use_cache=True)
    finally:
        stack.reset()
    out=[{"tokens":row,"first_eos":e} for row,e in zip(paths,first_eos,strict=True)]
    for row in out:
        if row["first_eos"] is None:
            assert len(row["tokens"])==cap
        else:
            assert row["first_eos"]["step"]==len(row["tokens"])+1<=cap
    return out


def clipped(trace,limit):
    e=trace["first_eos"]
    if e is not None and e["step"]<=limit:
        assert len(trace["tokens"])<limit
        return trace["tokens"],"eos"
    assert len(trace["tokens"])>=limit
    return trace["tokens"][:limit],"budget"


def runtime_check(torch,spec):
    cfg=spec["runtime"]
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==cfg["expected_gpu"]
    assert torch.cuda.is_bf16_supported()
    assert all(packages.version(k)==cfg[k] for k in ("torch","tokenizers","transformers"))


def prepared(model_root,spec):
    from transformers import AutoTokenizer
    seal=read(ROOT/"source-seal.json")
    assert seal["protocol_sha256"]==sha(ROOT/"protocol.json")
    assert seal["full_E144_components_excluded"]==280 and seal["gold_present_in_inference_stage"] is False
    assert sha(ROOT/"selection.json")==spec["selection_sha256"]
    p=read(ROOT/"selection.json")
    wanted=spec["model"]
    assert (p["model"],p["selected_recipe"],p["selected_kl_weight"],p["seeds"])==(
           wanted["id"],wanted["recipe"],wanted["kl"],wanted["seeds"])
    assert sha(ROOT/"checkpoints.json")==seal["checkpoint_manifest_sha256"]
    models_info=read(ROOT/"checkpoints.json")
    assert set(models_info["models"])=={ident(row) for row in models(spec)}
    assert all(sha(model_root/"model"/key)==value for key,value in seal["tokenizer_sha256"].items())
    return seal,models_info["models"],AutoTokenizer.from_pretrained(model_root/"model",local_files_only=True)


def attested_load(loader,root,triple,declared):
    net,tok,stack,meta=loader(root,*triple)
    pin=declared[ident(triple)]
    assert all(json.loads(json.dumps(meta[k]))==v for k,v in pin.items() if k!="selection_sha256")
    assert net.config.model_type=="llama" and net.config._attn_implementation=="sdpa"
    assert str(net.dtype)=="torch.bfloat16" and not net.training and tok.pad_token_id is not None
    generation=root/"model"/"generation_config.json"
    origin={"effective_eos_ids":config_eos(net),
            "generation_config_file_sha256":sha(generation) if generation.is_file() else None,
            "base_config_sha256":sha(root/"model"/"config.json"),
            "pad_token_id":tok.pad_token_id}
    return net,tok,stack,meta,origin


def guard(start,max_s):
    if monotonic()-start>max_s:
        raise BudgetStop("The measured allocation budget elapsed")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--model-root",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import CONTEXT,cache_check,generate,next_logits,pad
    started=monotonic()
    spec=plan()
    assert CONTEXT==spec["context"] and spec["decode"]==96 and spec["prefix"]==32 and spec["batch"]==8
    runtime_check(torch,spec)
    seal,pins,tokenizer=prepared(args.model_root,spec)
    timing=spec["timing"]
    assert not (ROOT/"gold.json").exists()
    _,timing_rows=encode_panel(ROOT,"timing",tokenizer,spec,seal)
    bench_batches=2*seal["panels"]["benchmark"]["size"]//spec["batch"]
    assert bench_batches==32
    big=seal["panels"]["benchmark"]["max_prompt_width"]
    rng=Random(1118761)
    worst=[[rng.randrange(1000,10000) for _ in range(big)] for _ in range(spec["batch"])]
    preflight={}
    def read_model(triple):
        t0=monotonic()
        parts=attested_load(load_checkpoint,args.model_root,triple,pins)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return (*parts,monotonic()-t0)
    def timed(rows,net,tok,stack,force=False):
        torch.cuda.synchronize()
        t0=monotonic()
        result=greedy(torch,pad,next_logits,net,stack,tok,rows,spec["decode"],force=force)
        torch.cuda.synchronize()
        return result,monotonic()-t0
    try:
        for triple in models(spec):
            guard(started,timing["allow_max_s"])
            key=ident(triple)
            net,tok,stack,meta,origin,load=read_model(triple)
            compatibility=cache_check(net,stack,tok)
            validated=0
            natural=[]
            for variant,rows in timing_rows.items():
                groups=batch_order(rows,spec["batch"])
                for i,idx in enumerate(groups):
                    prompts=[rows[j] for j in idx]
                    traces,dt=timed(prompts,net,tok,stack)
                    natural.append(dt)
                    if i==0:
                        historical=[]
                        old_text=generate(net,stack,tok,prompts,"gsm8k",max_new_tokens=spec["prefix"],
                                     trace=historical,numeric_stop_pattern=NEVER_NUMERIC)
                        new=[clipped(trace,spec["prefix"]) for trace in traces]
                        assert new==historical,"Historical 32-token greedy trace differs"
                        assert tok.batch_decode([r[0] for r in new],skip_special_tokens=True)==old_text
                        validated+=len(prompts)
            durations=[]
            for i in range(timing["warmups"]+timing["repeats"]):
                records,dt=timed(worst,net,tok,stack,True)
                assert all(len(x["tokens"])==96 and x["first_eos"] is None for x in records)
                if i>=timing["warmups"]:
                    durations.append(dt)
            peak=torch.cuda.max_memory_allocated()/2**20
            t0=monotonic()
            stack.close()
            del net,tok,stack
            collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            preflight[key]={"historical_exact_prefix_cases":validated,"historical_cache_fixture":compatibility,
                    "natural_timing_batches_s":natural,"forced_96_worst_b8_s":durations,
                    "load_s":load,"release_s":monotonic()-t0,"peak_allocated_mib":peak,
                    "effective_stop_config":origin}
    except BudgetStop:
        write(args.work/"terminal.json",{"status":"preflight-interrupted","completed_benchmark_checkpoints":0,
            "benchmark_prompts_deserialized":False,"timed_models":len(preflight)})
        raise
    pre_wall=monotonic()-started
    projected=timing["slack"]*sum(max(v["forced_96_worst_b8_s"])*bench_batches+v["load_s"]+v["release_s"]
                                  for v in preflight.values())
    total=pre_wall+timing["leave_s"]+projected
    go=total<=timing["allow_max_s"] and all(v["peak_allocated_mib"]<=timing["max_peak_mib"]
                                           for v in preflight.values())
    write(args.work/"timing-admission.json",{"go":go,"projected_all_in_s":total,"projected_main_s":projected,
        "preflight_wall_s":pre_wall,"checkpoints":preflight,"maximum_width":big,"main_b8_batches":224,
        "benchmark_prompts_deserialized_before_admission":False})
    print("E153 measured timing admission:",go,round(total,3),flush=True)
    if not go:
        write(args.work/"terminal.json",{"status":"timing-stop","completed_benchmark_checkpoints":0,
                                        "benchmark_prompts_deserialized":False})
        return
    cases,bench=encode_panel(ROOT,"benchmark",tokenizer,spec,seal)
    output={}
    try:
        for triple in models(spec):
            guard(started,timing["reservation_s"]-timing["leave_s"])
            key=ident(triple)
            net,tok,stack,meta,origin,load=read_model(triple)
            assert origin==preflight[key]["effective_stop_config"]
            measurements=[]
            views={}
            for variant,rows in bench.items():
                slots={}
                for ix in batch_order(rows,spec["batch"]):
                    guard(started,timing["reservation_s"]-timing["leave_s"])
                    traces,dt=timed([rows[i] for i in ix],net,tok,stack)
                    measurements.append(dt)
                    for i,tr in zip(ix,traces,strict=True):
                        slots[cases[i]["id"]]=tr
                views[variant]=slots
            filename=args.work/f"output-{key}.json"
            write(filename,{"run":key,"source_seal_sha256":sha(ROOT/"source-seal.json"),
              "selection_sha256":spec["selection_sha256"],"adapter_sha256":meta["adapter_sha256"],
              "runtime_gpu":torch.cuda.get_device_name(),"token_traces":views,
              "original_effective_stop_config":origin,"b8_timings_s":measurements,
              "model_load_s":load,"peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20})
            output[key]=sha(filename)
            stack.close()
            del net,tok,stack
            collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("Closed",key,"with matched wording pairs",flush=True)
    except BudgetStop:
        write(args.work/"terminal.json",{"status":"budget-stop","completed_benchmark_checkpoints":len(output),
                                        "benchmark_prompts_deserialized":True,"private_output_sha256":output})
        raise
    write(args.work/"terminal.json",{"status":"complete","completed_benchmark_checkpoints":len(output),
          "benchmark_prompts_deserialized":True,"private_output_sha256":output,
          "timing_admission_sha256":sha(args.work/"timing-admission.json"),"protocol_sha256":sha(ROOT/"protocol.json"),
          "program_wall_s":monotonic()-started})


if __name__=="__main__":
    main()
