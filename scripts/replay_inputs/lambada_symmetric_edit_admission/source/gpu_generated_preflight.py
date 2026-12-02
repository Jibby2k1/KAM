"""E222 authorized generated-only GPU continuation. No callable native input route."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from common import key, require, validate_public
from distal_geometry import build
from generated_qualification import HERE, causal_future, fp, lock_and_ancestry, one_boundary, save
from legacy_runner import clear, guard, peaks, runtime
from probe import full_fixture_rows, timing_rows
from run_crossover import opened
from run_layerwise import locked
from symmetric_edit import BOUNDARIES


def main(model,output):
    import torch

    lock=lock_and_ancestry()
    cfg,_,e214,source,base,models=locked()
    limits=e214["limits"]
    shape=validate_public(source,cfg)
    actual=runtime(torch,model,cfg,base)
    require([s["ceiling"] for s in shape]==lock["gpu_generated_widths"] and
            [s["max_target_tokens"] for s in shape]==lock["gpu_generated_target_widths"],
            "E214 fixed B8 shape receipt differs")
    started=monotonic()
    reports={}
    all_pass=True
    peak=0
    with torch.inference_mode():
        for assignment in e214["checkpoints"]:
            guard(started,limits)
            tag=key(assignment)
            dec,pad,_,load=opened(SimpleNamespace(model_root=model),assignment,cfg,models)
            evidence={}
            for item in shape:
                guard(started,limits)
                width=item["ceiling"]
                t=item["max_target_tokens"]
                b=build(torch,timing_rows([(width+1-t,t)]*cfg["batch"],lock["generated_coordinate_seed"]+width),
                        width,pad,"cuda")
                result={}
                for name in BOUNDARIES:
                    guard(started,limits)
                    torch.cuda.synchronize()
                    before=monotonic()
                    proof=one_boundary(dec,b,name,lock,run_future=False)
                    torch.cuda.synchronize()
                    proof["synchronized_generated_boundary_s"]=monotonic()-before
                    result[name]=proof
                    all_pass=all_pass and proof["all_live_numeric_gates_passed"]
                    peak=max(peak,max(peaks(torch).values()))
                    require(peak<=limits["allocator_cap_bytes"],"generated E222 device allocator cap missed")
                evidence[str(width)]=result
            seeds=(lock["generated_coordinate_seed"],lock["generated_coordinate_seed"]+1)
            mixed=[dict(r,id=i) for i,r in enumerate([r for seed in seeds for r in full_fixture_rows(seed)])]
            long=build(torch,mixed,64,pad,"cuda")
            future={}
            for boundary in BOUNDARIES:
                guard(started,limits)
                item=causal_future(dec,boundary,long,lock)
                all_pass=all_pass and all(x["base_gate"] and x["future_mutant_gate"]
                       for x in item["numeric_gate_cross_reference"])
                future[boundary]=item
            peak=max(peak,max(peaks(torch).values()))
            require(peak<=limits["allocator_cap_bytes"],"generated future-canary allocator cap missed")
            dec.stack.close()
            del dec,b,long
            unload=clear(torch)
            reports[tag]={"widths":evidence,"teacher_forcing":future,"load_seconds":load,
                          "unload_seconds":unload}
    elapsed=monotonic()-started
    save(output,{"study":lock["study"],"native_fill":None,"native_wire_available":False,"role_map_available":False,
                 "generated_only":True,"runtime":actual,"e214_loaded_same_model_registry":True,
                 "protocol_sha256":fp(HERE/"PROTOCOL.md"),"lock_sha256":fp(HERE/"LOCK.json"),
                 "elapsed_seconds":elapsed,"peak_device_bytes":peak,
                 "generated_numeric_and_raw_parity_passed":bool(all_pass and elapsed<limits["application_s"]),
                 "generated_reports":reports})
    if not all_pass or elapsed>=limits["application_s"]:
        raise SystemExit(2)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    import os
    os.umask(0o077)
    try:
        main(a.model_root,a.output)
    except (RuntimeError,ValueError,OSError) as failure:
        if not a.output.exists():
            save(a.output,{"study":"kam-e222-symmetric-factorial-edit-generated-v1","state":"generated_technical_stop",
                    "error_type":type(failure).__name__,"native_fill":None,"native_wire_available":False,
                    "role_map_available":False,"generated_numeric_and_raw_parity_passed":False})
        raise
