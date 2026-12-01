"""Matched TabFact A/B scoring with a whole-roster worst-width timing gate."""
from argparse import ArgumentParser
from gc import collect
import importlib.metadata as packages
import json
from pathlib import Path
from random import Random
from time import monotonic

from common import ROOT,batches,digest,encode_panel,models,name,read,settings,write


class BudgetExceeded(RuntimeError):
    pass


def checked_runtime(torch,plan):
    wanted=plan["runtime"]
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==wanted["expected_gpu"]
    assert torch.cuda.is_bf16_supported()
    for pkg in ("torch","transformers","tokenizers"):
        assert packages.version(pkg)==wanted[pkg]


def load_plan(model_root,plan):
    from transformers import AutoTokenizer
    seal=read(ROOT/"source-seal.json")
    p=plan["model"]
    assert digest(ROOT/"selection.json")==p["selection_sha256"]
    choice=read(ROOT/"selection.json")
    assert (choice["model"],choice["selected_recipe"],choice["selected_kl_weight"],choice["seeds"])==(
        p["id"],p["recipe"],p["kl"],p["seeds"])
    assert seal["qualification_sha256"]==plan["qualification_sha256"] and seal["labels_in_inference_wire"] is False
    assert (seal["held_counts"]["maximum_width"],seal["held_counts"]["all_source_prompts"])==(
        plan["maximum_width"],plan["benchmark_views"])
    assert digest(ROOT/"checkpoints.json")==seal["checkpoint_manifest_sha256"]
    pins=read(ROOT/"checkpoints.json")
    assert set(pins["models"])=={name(x) for x in models(plan)}
    assert pins["selection_sha256"]==p["selection_sha256"]
    assert all(digest(model_root/"model"/f)==v for f,v in seal["tokenizer_sha256"].items())
    tokenizer=AutoTokenizer.from_pretrained(model_root/"model",local_files_only=True)
    assert [tokenizer(x,add_special_tokens=False)["input_ids"] for x in ("A","B")]==[
            [v] for v in plan["label_token_ids"]]
    return seal,pins["models"],tokenizer


def attested_load(loader,root,triple,pins):
    net,tok,stack,receipt=loader(root,*triple)
    expected={a:b for a,b in pins[name(triple)].items() if a!="selection_sha256"}
    assert all(json.loads(json.dumps(receipt[k]))==v for k,v in expected.items())
    assert net.config.model_type=="llama" and net.config._attn_implementation=="sdpa"
    assert not net.training and str(net.dtype)=="torch.bfloat16" and tok.pad_token_id is not None
    return net,tok,stack,receipt


def read_batch(torch,pad,next_logits,model,tokenizer,stack,rows,ab):
    stack.reset()
    torch.cuda.synchronize()
    start=monotonic()
    x,mask=pad(rows,tokenizer.pad_token_id)
    logits,_=next_logits(model,stack,x,mask)
    assert logits.dtype==torch.float32 and mask.dtype==torch.bool
    paired=logits[:,ab].cpu()
    torch.cuda.synchronize()
    elapsed=monotonic()-start
    stack.reset()
    assert paired.shape==(4,2) and torch.isfinite(paired).all()
    return paired.tolist(),elapsed


def check_time(start,seconds):
    if monotonic()-start>seconds:
        raise BudgetExceeded("Application deadline reached before allocation expiry")


def main():
    pa=ArgumentParser(description=__doc__)
    pa.add_argument("--model-root",type=Path,required=True)
    pa.add_argument("--work",type=Path,required=True)
    args=pa.parse_args()
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import CONTEXT,next_logits,pad
    begin=monotonic()
    plan=settings()
    conf=plan["timing"]
    assert CONTEXT==plan["context"] and plan["batch"]==4 and plan["maximum_width"]<=CONTEXT
    checked_runtime(torch,plan)
    seal,pins,tokenizer=load_plan(args.model_root,plan)
    hashes={}
    def read_model(triple):
        begin_load=monotonic()
        net,tok,stack,meta=attested_load(load_checkpoint,args.model_root,triple,pins)
        torch.cuda.synchronize()
        model_load=monotonic()-begin_load
        torch.cuda.reset_peak_memory_stats()
        return net,tok,stack,meta,model_load
    def measured(rows,net,tok,stack):
        return read_batch(torch,pad,next_logits,net,tok,stack,rows,plan["label_token_ids"])
    random=Random(460851)
    probe=[[random.randrange(1000,10000) for _ in range(plan["maximum_width"])] for _ in range(4)]
    preruns={}
    batches_per_model=plan["benchmark_views"]//plan["batch"]
    assert batches_per_model==999
    try:
        for triple in models(plan):
            check_time(begin,conf["max_projected_all_in_s"])
            net,tok,stack,meta,load=read_model(triple)
            elapsed=[]
            for i in range(conf["warmups"]+conf["repeats"]):
                _,dt=measured(probe,net,tok,stack)
                if i>=conf["warmups"]:
                    elapsed.append(dt)
            peak=torch.cuda.max_memory_allocated()/2**20
            drop=monotonic()
            stack.close()
            del net,tok,stack
            collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            preruns[name(triple)]={"measured_b4_batch_s":elapsed,"load_s":load,"unload_s":monotonic()-drop,
                                  "peak_allocated_mib":peak}
    except BudgetExceeded:
        write(args.work/"terminal.json",{"status":"timing-interrupted","completed_models":0,
          "benchmark_prompts_deserialized":False,"timed_checkpoints":len(preruns),"elapsed_s":monotonic()-begin})
        raise
    pre_elapsed=monotonic()-begin
    expected=conf["multiplier"]*sum(max(r["measured_b4_batch_s"])*batches_per_model+r["load_s"]+r["unload_s"]
                                    for r in preruns.values())
    projection=pre_elapsed+expected+conf["decommission_s"]
    go=projection<=conf["max_projected_all_in_s"] and all(r["peak_allocated_mib"]<=conf["max_peak_mib"]
                             for r in preruns.values())
    write(args.work/"timing-admission.json",{"go":go,"projected_all_in_s":projection,"projected_main_s":expected,
          "preflight_elapsed_s":pre_elapsed,"batch_size":4,"timed_width":plan["maximum_width"],
          "benchmark_batches_per_model":batches_per_model,"checkpoints":preruns,
          "benchmark_prompts_deserialized_before_timing_pass":False})
    print("TabFact timing admission:",go,round(projection,3),flush=True)
    if not go:
        write(args.work/"terminal.json",{"status":"timing-stop","completed_models":0,
                                      "benchmark_prompts_deserialized":False,"elapsed_s":monotonic()-begin})
        return
    encoded=encode_panel(ROOT,tokenizer,seal,plan)
    run_batches=batches(encoded)
    assert len(run_batches)==batches_per_model
    try:
        for triple in models(plan):
            check_time(begin,conf["reservation_s"]-conf["decommission_s"])
            key=name(triple)
            net,tok,stack,meta,load=read_model(triple)
            results={case:[None,None] for case in encoded}
            elapsed=[]
            for block in run_batches:
                check_time(begin,conf["reservation_s"]-conf["decommission_s"])
                f,dt=measured([x[2] for x in block],net,tok,stack)
                elapsed.append(dt)
                for (ident,order,_),ab in zip(block,f,strict=True):
                    assert results[ident][order] is None
                    results[ident][order]=ab
            assert all(len(pair)==2 and all(x is not None for x in pair) for pair in results.values())
            name_out=args.work/f"output-{key}.json"
            write(name_out,{"checkpoint":key,"archive_adapter_sha256":meta["adapter_sha256"],
              "source_seal_sha256":digest(ROOT/"source-seal.json"),"runtime_gpu":torch.cuda.get_device_name(),
              "model_load_s":load,"timing_s":elapsed,"peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
              "logits_by_pair":results})
            hashes[key]=digest(name_out)
            stack.close()
            del net,tok,stack
            collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("Completed",key,"with",len(results),"source rows",flush=True)
    except BudgetExceeded:
        write(args.work/"terminal.json",{"status":"budget-stop","completed_models":len(hashes),
                                      "benchmark_prompts_deserialized":True,"elapsed_s":monotonic()-begin})
        raise
    write(args.work/"terminal.json",{"status":"complete","completed_models":len(hashes),
          "benchmark_prompts_deserialized":True,"outputs":hashes,"elapsed_s":monotonic()-begin,
          "protocol_sha256":digest(ROOT/"protocol.json"),"admission_sha256":digest(args.work/"timing-admission.json")})


if __name__=="__main__":
    main()
