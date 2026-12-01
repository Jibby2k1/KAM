"""One-reservation timing gate and matched whole-passage DROP generation."""
from argparse import ArgumentParser
from contextlib import contextmanager
from gc import collect
import importlib.metadata as pkg
import json
import re
from pathlib import Path
from time import monotonic

from common import HERE, checked_panel, model_id, model_runs, plan, read, sha, write


NEVER_NUMERIC = re.compile(r"(?!)")


class BudgetExceeded(RuntimeError):
    pass


def check_runtime(spec,torch):
    assert torch.cuda.device_count()==1,"Exactly one visible GPU required"
    assert torch.cuda.get_device_name()==spec["runtime"]["expected_gpu"]
    for module in ("torch","transformers","tokenizers"):
        assert pkg.version(module)==spec["runtime"][module],f"Runtime {module} differs"
    assert torch.cuda.is_bf16_supported()


def prepare_assigned(modelroot,spec):
    from transformers import AutoTokenizer
    from common import checked_panel
    select_path=HERE/"selection.json"
    assert sha(select_path)==spec["selection_sha256"]
    selected=read(select_path)
    assert (selected["model"],selected["selected_recipe"],selected["selected_kl_weight"],selected["seeds"])==(
        spec["model"]["id"],spec["model"]["recipe"],spec["model"]["kl"],spec["model"]["seeds"])
    frozen=read(HERE/"source-seal.json")
    assert frozen["protocol_sha256"]==sha(HERE/"protocol.json")
    for n,pin in frozen["tokenizer_sha256"].items():
        assert sha(modelroot/"model"/n)==pin
    tok=AutoTokenizer.from_pretrained(modelroot/"model",local_files_only=True)
    pins=read(HERE/"checkpoints.json")
    assert pins["selection_sha256"]==spec["selection_sha256"]
    assert set(pins["models"])=={model_id(t) for t in model_runs(spec)}
    return frozen,pins["models"],tok


def assert_loaded(model,tok,meta,checkpoint,spec):
    expected={k:v for k,v in checkpoint.items() if k!="selection_sha256"}
    assert all(json.loads(json.dumps(meta[k]))==v for k,v in expected.items()),"Loaded checkpoint differs from historical attestation"
    assert model.config.model_type=="llama" and model.config._attn_implementation=="sdpa"
    assert str(model.dtype)=="torch.bfloat16" and tok.pad_token_id is not None
    assert not model.training


@contextmanager
def force_length(model,force):
    old=model.generation_config.eos_token_id
    if force:
        model.generation_config.eos_token_id=[]
    try:
        yield
    finally:
        model.generation_config.eos_token_id=old


def generated(reader,torch,model,stack,tok,rows,spec,force=False):
    trace=[]
    torch.cuda.synchronize()
    start=monotonic()
    with force_length(model,force):
        result=reader(model,stack,tok,rows,"gsm8k",max_new_tokens=spec["steps"],
                      trace=trace,numeric_stop_pattern=NEVER_NUMERIC)
    torch.cuda.synchronize()
    elapsed=monotonic()-start
    assert len(result)==len(trace)==len(rows)
    assert all(reason in ("eos","budget") and len(ids)<=spec["steps"] for ids,reason in trace)
    if force:
        assert all(reason=="budget" and len(ids)==spec["steps"] for ids,reason in trace)
    return result,[{"stop":reason,"generated":len(ids)} for ids,reason in trace],elapsed


def fixed_order(encoded,batch):
    order=sorted(range(len(encoded)),key=lambda i:(len(encoded[i]),i))
    assert len(order)%batch==0
    return [order[i:i+batch] for i in range(0,len(order),batch)]


def runtime_budget(start,seconds):
    if monotonic()-start > seconds:
        raise BudgetExceeded("Hard application budget reached")


def memory_mib(torch):
    return torch.cuda.max_memory_allocated()/2**20


def drop_model(model,stack):
    stack.close()


def timing(root,modelroot,torch,loader,reader,cache,tok,encoded,pins,seal,spec,started):
    registered=spec["timing"]
    results={}
    batch=spec["batch"]
    groups=fixed_order(encoded,batch)
    longest=seal["panels"]["benchmark"]["max_width"]
    shape_widths=(max(32,longest//2),longest)
    sample=tok(" 52",add_special_tokens=False)["input_ids"][-1]
    assert len(shape_widths)==registered["shapes_per_model"]
    preflight_begin=monotonic()
    for checkpoint in model_runs(spec):
        runtime_budget(started,registered["max_projection_s"])
        key=model_id(checkpoint)
        load_start=monotonic()
        model,local_tok,stack,meta=loader(modelroot,*checkpoint)
        torch.cuda.synchronize()
        load_s=monotonic()-load_start
        assert_loaded(model,local_tok,meta,pins[key],spec)
        assert tok.pad_token_id in (None,local_tok.pad_token_id)
        torch.cuda.reset_peak_memory_stats()
        parity=cache(model,stack,local_tok)
        timings=[]
        for idx in groups:
            _,_,elapsed=generated(reader,torch,model,stack,local_tok,[encoded[i] for i in idx],spec)
            timings.append(elapsed)
        shapes={}
        for width in shape_widths:
            fake=[[sample]*width for _ in range(batch)]
            repeats=[]
            for i in range(registered["warmups_per_shape"]+registered["repeats_per_shape"]):
                _,_,dt=generated(reader,torch,model,stack,local_tok,fake,spec,force=True)
                if i>=registered["warmups_per_shape"]:
                    repeats.append(dt)
            shapes[str(width)]=repeats
        peak=memory_mib(torch)
        t0=monotonic()
        drop_model(model,stack)
        del model,stack,local_tok
        collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        unload_s=monotonic()-t0
        results[key]={"model_load_s":load_s,"model_unload_s":unload_s,"peak_allocated_mib":peak,
                      "independent_timing_batch_s":timings,"forced_32_full_batch_s":shapes,
                      "inherited_cache_fixture":parity}
    projected=sum(max(max(v) for v in row["forced_32_full_batch_s"].values())*
                  (seal["panels"]["benchmark"]["size"]//spec["batch"])*registered["slack_factor"]
                  +registered["slack_factor"]*(row["model_load_s"]+row["model_unload_s"]) for row in results.values())
    preflight=monotonic()-started
    projected_all=preflight+projected+registered["minimum_decommission_s"]
    go=(all(r["peak_allocated_mib"]<=registered["peak_allocated_cap_mib"] for r in results.values()) and
        projected_all<=registered["max_projection_s"])
    receipt={"checkpoints":results,"benchmark_batches":len(results)*seal["panels"]["benchmark"]["size"]//spec["batch"],
             "used_timing_prompt_roster_only":True,"forced_widths":list(shape_widths),"preflight_elapsed_s":preflight,
             "timing_loop_s":monotonic()-preflight_begin,"projected_main_s":projected,
             "projected_all_in_s":projected_all,"go":go,"limit_projection_s":registered["max_projection_s"],
             "allocation_ceiling_s":registered["reservation_s"],"benchmark_prompts_deserialized_before_timing_pass":False}
    write(root/"timing-admission.json",receipt)
    print("Timing admission:",go,"projected seconds:",round(projected_all,3),flush=True)
    return receipt


def main():
    pa=ArgumentParser(description=__doc__)
    pa.add_argument("--work",type=Path,required=True)
    pa.add_argument("--model-root",type=Path,required=True)
    args=pa.parse_args()
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import CONTEXT, cache_check, generate
    started=monotonic()
    spec=plan()
    assert CONTEXT==spec["context"]
    check_runtime(spec,torch)
    seal,pins,tokenizer=prepare_assigned(args.model_root,spec)
    _,timing_ids=checked_panel(HERE,"timing",tokenizer,spec,seal)
    admission=timing(args.work,args.model_root,torch,load_checkpoint,generate,cache_check,tokenizer,timing_ids,
                     pins,seal,spec,started)
    if not admission["go"]:
        write(args.work/"terminal.json",{"status":"preflight-stop","benchmark_prompt_opened":False,"complete_models":0})
        return
    rows,ids=checked_panel(HERE,"benchmark",tokenizer,spec,seal)
    groups=fixed_order(ids,spec["batch"])
    allowed=spec["timing"]["reservation_s"]-spec["timing"]["minimum_decommission_s"]
    complete={}
    started_bench=monotonic()
    try:
        for triple in model_runs(spec):
            runtime_budget(started,allowed)
            s0=monotonic()
            key=model_id(triple)
            net,tok,stack,meta=load_checkpoint(args.model_root,*triple)
            torch.cuda.synchronize()
            assert_loaded(net,tok,meta,pins[key],spec)
            load_s=monotonic()-s0
            torch.cuda.reset_peak_memory_stats()
            written={}
            batch_timing=[]
            for idx in groups:
                runtime_budget(started,allowed)
                completion,trace,elapsed=generated(generate,torch,net,stack,tok,[ids[i] for i in idx],spec)
                batch_timing.append(elapsed)
                for i,text,m in zip(idx,completion,trace,strict=True):
                    written[i]={"id":rows[i]["id"],"completion":text.strip(),**m}
            result=args.work/f"output-{key}.json"
            write(result,{"run":key,"prompt_sha256":seal["panels"]["benchmark"]["sha256"],
                          "selection_sha256":spec["selection_sha256"],"gpu":torch.cuda.get_device_name(),
                          "adapter_sha256":meta["adapter_sha256"],"benchmark_batch_s":batch_timing,
                          "load_s":load_s,"peak_allocated_mib":memory_mib(torch),
                          "rows":[written[i] for i in range(len(rows))]})
            complete[key]=sha(result)
            drop_model(net,stack)
            del net,tok,stack
            collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("Complete",key,"with",len(written),"sealed continuations",flush=True)
    except BudgetExceeded:
        write(args.work/"terminal.json",{"status":"budget-stop","benchmark_prompt_opened":True,
                                         "complete_models":len(complete),"output_sha256":complete})
        raise
    write(args.work/"terminal.json",{"status":"all-models-complete","output_sha256":complete,
          "complete_models":len(complete),"benchmark_prompt_opened":True,"benchmark_s":monotonic()-started_bench,
          "program_s":monotonic()-started,"admission_sha256":sha(args.work/"timing-admission.json"),
          "protocol_sha256":sha(HERE/"protocol.json")})


if __name__=="__main__":
    main()
