"""Seal all E190 crossover likelihood components using only the inherited blind E180 wire."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, key, plan, read, require, validate_public, write
from crossover import Decoder, MODES, audit
from distal_geometry import build
from legacy_runner import clear, guard, model_setup, peaks, projection, runtime
from probe import full_fixture_rows, timing_rows
from runner import setup_inputs, validate_distal_wire


STUDY = "kam-e190-neighbor-content-location-same-source-v1"


def opened(args, assignment, cfg, models):
    native,pad,meta,load=model_setup(args.model_root,assignment,cfg,models)
    return Decoder(native.torch,native.model,native.stack,native.precision),pad,meta,load


def measure(decoder, active, width, pad, mode):
    decoder.torch.cuda.synchronize()
    start=monotonic()
    batch=build(decoder.torch,active,width,pad,"cuda")
    out=decoder.evaluate(batch,mode)
    decoder.torch.cuda.synchronize()
    return out,monotonic()-start


def order(n):
    i=n%len(MODES)
    return MODES[i:]+MODES[:i]


def preflight(args, cfg, source, models, limits, started):
    import torch

    cases={}
    shapes=validate_public(source,cfg)
    for i,assignment in enumerate(cfg["checkpoints"]):
        guard(started,limits)
        dec,pad,_,load=opened(args,assignment,cfg,models)
        generated=build(torch,full_fixture_rows(505893),64,pad,"cuda")
        canary=audit(torch,dec,generated)
        require(all(x["dtype"]=="torch.bfloat16" for x in canary["branches"].values()),"Wrong generated projection dtype")
        timing={}
        for j,shape in enumerate(shapes):
            w,t=shape["ceiling"],shape["max_target_tokens"]
            rows=timing_rows([(w+1-t,t)]*8,505893+j+1)
            measured={m:[] for m in MODES}
            for rep in range(1+limits["repeated_shapes"]):
                for mode in order(i+j+rep):
                    guard(started,limits)
                    _,seconds=measure(dec,rows,w,pad,mode)
                    if rep:
                        measured[mode].append(seconds)
            timing[str(w)]=measured
        peak=peaks(torch)
        dec.stack.close()
        del dec,generated
        unload=clear(torch)
        trial=args.work/"generated-receipt-io.json"
        before=monotonic()
        write(trial,{m:[dict(id=j,target_tokens=3,context_tokens=128,
                            word_nll=12.1234,greedy_word=0,greedy_tokens=0) for j in range(cfg["rows"])]
                     for m in MODES},sync=True)
        flush=monotonic()-before
        trial.unlink()
        cases[key(assignment)]={"generated":canary,"peak":peak,"load_s":load,"unload_s":unload,"flush_s":flush,
                                "seconds_by_shape_mode":timing}
    spent=monotonic()-started
    decision=projection(cases,spent,shapes,limits,len(cfg["checkpoints"]))
    return {**decision,"checkpoints":cases,"held_wire_opened":False,"roles_available":False,
            "limits":limits,"modes":MODES,"generated_elapsed_s":spent}


def actual(args,cfg,source,models,limits,started):
    import torch

    wire=checked(args.held,source["held_wire_sha256"])
    vocab=read(args.model_root/"model"/"config.json")["vocab_size"]
    by_width=validate_distal_wire(wire,source,cfg,vocab)
    count=source["b8_batches_per_mode"]
    hashes={}
    for index,assignment in enumerate(cfg["checkpoints"]):
        guard(started,limits)
        tag=key(assignment)
        dec,pad,meta,load=opened(args,assignment,cfg,models)
        rows={m:[] for m in MODES}
        elapsed={m:0.0 for m in MODES}
        batches=0
        for width,incoming in by_width.items():
            for offset in range(0,len(incoming),8):
                active=incoming[offset:offset+8]
                for m in order(index+batches):
                    guard(started,limits)
                    out,s=measure(dec,active,width,pad,m)
                    require(max(peaks(torch).values())<=limits["allocator_cap_bytes"],"Live device memory cap exceeded")
                    rows[m].extend(dict(value,id=item["id"]) for value,item in zip(out,active,strict=True))
                    elapsed[m]+=s
                batches+=1
        require(batches==count,"Inherited E180 physical B8 batch count changed")
        for result in rows.values():
            result.sort(key=lambda x:x["id"])
            require([x["id"] for x in result]==list(range(cfg["rows"])),"Missing or changed held order")
        hashes[tag]=write(args.work/f"private-{tag}.json",{"checkpoint":tag,"by_mode":rows,
                "seconds_by_mode":elapsed,"batches_by_mode":{m:count for m in MODES},"model_load_s":load,
                "peak":peaks(torch),"adapter_sha256":meta["adapter_sha256"],"held_wire_sha256":source["held_wire_sha256"]},sync=True)
        dec.stack.close()
        del dec
        clear(torch)
    return hashes


def main(args):
    import torch

    start=monotonic()
    args.work.mkdir(mode=0o700)
    terminal=args.work/"terminal.json"
    stage="preflight"
    try:
        cfg=plan()
        source,base,models=setup_inputs(cfg)
        limits=read(HERE/"CROSSOVER_LIMITS.json")
        require(limits["physical_s"]==1800 and limits["allocator_cap_bytes"]==80*2**30,
                "E190 allocation limits changed")
        test=checked(HERE/"crossover-fixture.json",args.fixture)
        require(test["passed"] and not test["native_opened"] and digest(HERE/"CROSSOVER_PROTOCOL.md")==args.protocol,
                "Generated fixture or scope not authenticated")
        observed=runtime(torch,args.model_root,cfg,base)
        admit=preflight(args,cfg,source,models,limits,start)
        admission_sha=write(args.work/"timing-admission.json",admit,sync=True)
        if not admit["go"]:
            write(terminal,{"status":"resource-stop-before-wire","held_wire_opened":False,
                            "admission_sha256":admission_sha},sync=True)
            return
        stage="held"
        seals=actual(args,cfg,source,models,limits,start)
        result=write(args.work/"score-seal.json",{"study":STUDY,"modes":MODES,"runtime":observed,
                       "protocol_sha256":args.protocol,"fixture_sha256":args.fixture,"admission_sha256":admission_sha,
                       "held_wire_opened_after_admission":True,"scorer_roles_available":False,
                       "same_e180_wire_sha256":source["held_wire_sha256"],"source_receipt_sha256":cfg["source_receipt_sha256"],
                       "raw":seals},sync=True)
        write(terminal,{"status":"sealed-complete","held_wire_opened":True,"score_seal_sha256":result,
                        "elapsed_seconds":monotonic()-start},sync=True)
    except (AssertionError,ValueError,RuntimeError,OSError):
        if not terminal.exists():
            write(terminal,{"status":stage+"-execution-stop","held_wire_opened":stage=="held","grade_ready":False},sync=True)
        raise


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("model-root","work","held"):
        parser.add_argument("--"+name,required=True,type=Path)
    for name in ("protocol","fixture"):
        parser.add_argument("--"+name,required=True)
    main(parser.parse_args())
