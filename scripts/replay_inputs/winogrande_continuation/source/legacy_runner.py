"""HPG E164 generated admission followed by sealed final-word likelihood scoring."""
from argparse import ArgumentParser
from gc import collect
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np

from common import HERE, checked, digest, key, plan, read, require, validate_public, validate_wire, write
from geometry import Decoder, build, canary


class Budget(RuntimeError):
    pass


def guard(started,limits):
    if monotonic()-started > limits["application_s"]:
        raise Budget("E164 application wall guard exhausted")


def generated_rows(lengths,seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for i,(context,target) in enumerate(lengths):
        rows.append({"id":i,"context":rng.integers(4,91,size=context).tolist(),
                     "target":rng.integers(4,91,size=target).tolist()})
    return rows


def runtime(torch,root,cfg,source):
    from kam_adapter_preservation import model_identity
    obs={p:version(p) for p in ("torch","transformers","tokenizers")}
    obs["gpu"]=torch.cuda.get_device_name()
    want=cfg["model"]
    require(obs==cfg["runtime"] and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),
            "Unexpected GPU, runtime or BF16 availability")
    require(model_identity(root)[:2]==(want["id"],want["revision"]) and
           digest(root/"model-sha256.txt")==want["historical_model_sha256"],"Wrong registered Llama package")
    for filename,fp in source["stack_tokenizer_file_pins"].items():
        require(digest(root/"model"/filename)==fp,"Changed base tokenizer or native context metadata")
    require(read(root/"model"/"config.json")["max_position_embeddings"]==cfg["context_native_limit"],
            "Registered native context differs")
    return obs


def model_setup(root,assignment,cfg,pins):
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from kam_pretrained_adapters import mixed_precision
    start=monotonic()
    torch.cuda.reset_peak_memory_stats()
    model,tok,stack,meta=load_checkpoint(root,*assignment)
    reference={k:v for k,v in pins[key(assignment)].items() if k!="selection_sha256"}
    import json
    require(all(json.loads(json.dumps(meta[k]))==v for k,v in reference.items()),"Historical model or adapter identity changed")
    require(model.config.model_type=="llama" and model.config._attn_implementation=="sdpa" and
            model.config.max_position_embeddings==cfg["context_native_limit"] and model.dtype==torch.bfloat16 and
            not model.training and tok.pad_token_id is not None and
            meta["new_trainable_parameters"]==(0 if assignment[-1]=="pretrained" else 2162688),
            "BF16/SDPA or exact adapter shape mismatch")
    torch.cuda.synchronize()
    return Decoder(torch,model,stack,mixed_precision),tok.pad_token_id,meta,monotonic()-start


def measured(decoder,rows,width,pad,mode,cfg):
    decoder.torch.cuda.synchronize()
    start=monotonic()
    tensor=build(decoder.torch,rows,width,pad,"cuda",keep=cfg["local_context"])
    out=decoder.evaluate(tensor,mode)
    decoder.torch.cuda.synchronize()
    return out,monotonic()-start


def peaks(torch):
    return {"allocated_bytes":int(torch.cuda.max_memory_allocated()),
            "reserved_bytes":int(torch.cuda.max_memory_reserved())}


def clear(torch):
    start=monotonic()
    collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return monotonic()-start


def io_trial(work,rows,tag):
    # Same result row schema/denominator and fsync path. No held input or model values.
    x={m:[{"id":i,"target_tokens":7,"context_tokens":128,"word_nll":12.123456789,
           "greedy_word":0,"greedy_tokens":0} for i in range(rows)] for m in ("full","local")}
    p=work/"generated-io-fixture.json"
    start=monotonic()
    write(p,{"checkpoint":tag,"by_mode":x},sync=True)
    p.unlink()
    return monotonic()-start


def projection(cases,spent,shapes,limits,n):
    require(len(cases)==n,"All seven actual assignments must complete preflight")
    projected=0.
    for measured_by_model in cases.values():
        projected+=measured_by_model["load_s"]+measured_by_model["unload_s"]+measured_by_model["flush_s"]
        for fixture in shapes:
            width=str(fixture["ceiling"])
            batches=(fixture["rows"]+7)//8
            projected+=batches*sum(max(t) for t in measured_by_model["seconds_by_shape_mode"][width].values())
    worst=max(max(row["peak"].values()) for row in cases.values())
    all_s=spent+limits["headroom"]*projected+limits["closure_s"]
    return {"projected_main_seconds_before_headroom":projected,"projected_all_in_s":all_s,
            "peak_observed_device_bytes":worst,
            "go":all_s<=limits["max_projected_s"] and worst<=limits["allocator_cap_bytes"]}


def preflight(args,started,cfg,shapes,pins):
    import torch
    runnable={}
    limits=cfg["timing"]
    for k,assignment in enumerate(cfg["checkpoints"]):
        guard(started,limits)
        tag=key(assignment)
        decoder,pad,_,load=model_setup(args.model_root,assignment,cfg,pins)
        generated=generated_rows([(17,1),(32,3),(35,4),(53,2)],cfg["canary"]["seed"])
        test=canary(decoder,generated,64,pad,"cuda",cfg["canary"])
        require(all(m["logits_dtype"]=="torch.bfloat16" for m in test["projection_checks"].values()),
                "Inherited BF16 autocast did not produce BF16 projection logits")
        timing={}
        for index,shape in enumerate(shapes):
            guard(started,limits)
            w=shape["ceiling"]
            t=shape["max_target_tokens"]
            rows=generated_rows([(w+1-t,t)]*cfg["batch"],cfg["canary"]["seed"]+1+index)
            seconds={m:[] for m in cfg["modes"]}
            for repe in range(1+limits["repeated_shapes"]):
                modes=cfg["modes"] if (index+repe+k)%2==0 else cfg["modes"][::-1]
                for mode in modes:
                    guard(started,limits)
                    _,value=measured(decoder,rows,w,pad,mode,cfg)
                    if repe:
                        seconds[mode].append(value)
            timing[str(w)]=seconds
        memory=peaks(torch)
        decoder.stack.close()
        del decoder
        unloaded=clear(torch)
        flush=io_trial(args.work,cfg["rows"],tag)
        runnable[tag]={"load_s":load,"unload_s":unloaded,"flush_s":flush,"peak":memory,
                       "seconds_by_shape_mode":timing,"generated":test}
        print("Generated shape admission completed for",tag,flush=True)
    spent=monotonic()-started
    verdict=projection(runnable,spent,shapes,limits,len(cfg["checkpoints"]))
    detail={**verdict,"actual_generated_preflight_seconds":spent,
            "checkpoints":runnable,"input_scope":"generated only from frozen public width census",
            "held_wire_read_before_admission":False,
            "max_time_s":limits["max_projected_s"],"max_memory_bytes":limits["allocator_cap_bytes"]}
    write(args.work/"timing-admission.json",detail,sync=True)
    return detail


def actual(args,started,cfg,panel,pins,source):
    import torch
    root_config=read(args.model_root/"model"/"config.json")
    by_bucket=validate_wire(panel,source,cfg,root_config["vocab_size"])
    limits=cfg["timing"]
    scores={}
    for k,assignment in enumerate(cfg["checkpoints"]):
        guard(started,limits)
        tag=key(assignment)
        decoder,pad,meta,load=model_setup(args.model_root,assignment,cfg,pins)
        by_mode={m:[] for m in cfg["modes"]}
        times={m:[] for m in cfg["modes"]}
        n=0
        for width,rows in by_bucket.items():
            for i in range(0,len(rows),cfg["batch"]):
                guard(started,limits)
                active=rows[i:i+cfg["batch"]]
                for mode in (cfg["modes"] if (n+k)%2==0 else cfg["modes"][::-1]):
                    outputs,duration=measured(decoder,active,width,pad,mode,cfg)
                    require(max(peaks(torch).values())<=limits["allocator_cap_bytes"],"Held device memory cap exceeded")
                    by_mode[mode].extend(dict(result,id=input_row["id"])
                                         for input_row,result in zip(active,outputs,strict=True))
                    times[mode].append(duration)
                n+=1
        for mode,rows in by_mode.items():
            rows.sort(key=lambda o:o["id"])
            require([row["id"] for row in rows]==list(range(cfg["rows"])),"Entire historical row order not sealed")
        used=peaks(torch)
        path=args.work/f"private-{tag}.json"
        note={"checkpoint":tag,"by_mode":by_mode,"seconds_by_mode":{m:sum(times[m]) for m in times},
              "batches_by_mode":{m:len(times[m]) for m in times},"model_load_s":load,"peak":used,
              "adapter_sha256":meta["adapter_sha256"],"held_wire_sha256":source["held_wire_sha256"]}
        scores[tag]=write(path,note,sync=True)
        decoder.stack.close()
        del decoder
        clear(torch)
        print("Sealed both likelihood conditions for",tag,flush=True)
    return scores


def main(args):
    import torch
    started=monotonic()
    cfg=plan()
    require(__debug__ and cfg["batch"]==8 and cfg["local_context"]==32,"Frozen runtime assertions or shapes changed")
    require(digest(HERE/"PROTOCOL.md")==cfg["protocol_sha256"],"Protocol changed")
    src=checked(args.public,cfg["source_receipt_sha256"])
    require(src["protocol_sha256"]==cfg["protocol_sha256"] and src["rows"]==cfg["rows"] and
            src["prepend_bos_token"] is False,"Unformatted token source provenance changed")
    shapes=validate_public(src,cfg)
    require(digest(HERE/"checkpoints.json")==cfg["model"]["checkpoint_roster_sha256"] and
            digest(HERE/"selection.json")==cfg["model"]["selection_sha256"],"Historical model selection changed")
    pins=read(HERE/"checkpoints.json")["models"]
    require(set(pins)=={key(t) for t in cfg["checkpoints"]},"Wrong matched assignment set")
    args.work.mkdir(mode=0o700)
    terminal=args.work/"terminal.json"
    try:
        rt=runtime(torch,args.model_root,cfg,src)
        admitted=preflight(args,started,cfg,shapes,pins)
    except Budget:
        write(terminal,{"status":"preflight-budget-stop","held_wire_opened":False},sync=True)
        return
    except (RuntimeError,ValueError,AssertionError):
        write(terminal,{"status":"preflight-execution-error","held_wire_opened":False},sync=True)
        raise
    admission_sha=digest(args.work/"timing-admission.json")
    if not admitted["go"]:
        write(terminal,{"status":"preflight-gate-stop","held_wire_opened":False,
                        "timing_admission_sha256":admission_sha},sync=True)
        return
    try:
        # This is the first read or hashing of the private held wire in the runner.
        data=checked(args.held,src["held_wire_sha256"])
        outcome=actual(args,started,cfg,data,pins,src)
    except Budget:
        write(terminal,{"status":"held-budget-stop","held_wire_opened":True,"grade_ready":False},sync=True)
        return
    except (RuntimeError,ValueError,AssertionError):
        write(terminal,{"status":"held-execution-error","held_wire_opened":True,"grade_ready":False},sync=True)
        raise
    result=args.work/"score-seal.json"
    write(result,{"study":cfg["study"],"model_scoring_complete":True,"raw_score_sha256":outcome,
                  "native_wire_sha256":src["held_wire_sha256"], "held_wire_opened_only_after_preflight":True,
                  "source_receipt_sha256":cfg["source_receipt_sha256"],
                  "plan_sha256":digest(HERE/"plan.json"),"timing_admission_sha256":admission_sha,
                  "full_and_local_equal_fixed_carrier_shape":True,"runtime":rt},sync=True)
    write(terminal,{"status":"sealed-complete","score_seal_sha256":digest(result),
                    "held_wire_opened":True,"elapsed_seconds":monotonic()-started},sync=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("model-root","work","public","held"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
