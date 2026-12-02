"""Generated gates then one untouched, blinded E225 native reader on separate authorization."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import checked, require, read, validate_public, write
from distal_geometry import build
from legacy_runner import guard, peaks, projection, runtime
from probe import timing_rows
from run_crossover import opened
from runner import validate_distal_wire
from causal_e225 import (ACTIVE, ARMS, CENTERS, HERE, MODES, SITES, check_e222, configure, numeric_pool, pool_pass, sha, suite)


def timing_run(dec,rows,width,pad,e222,strict=False):
    torch=dec.torch
    torch.cuda.synchronize()
    start=monotonic()
    b=build(torch,rows,width,pad,"cuda")
    x=suite(dec,b,e222,compare_no_hook=strict)
    torch.cuda.synchronize()
    return x,monotonic()-start


def generated(dec,pad,load,a,cfg,source,e222,lock,started):
    limits=lock["limits"]
    shapes=validate_public(source,cfg)
    safe={}
    receipts={}
    min_gate=True
    for j,s in enumerate(shapes):
        width,t=s["ceiling"],s["max_target_tokens"]
        rows=timing_rows([(width+1-t,t)]*cfg["batch"],lock["generated_seed"]+j)
        guard(started,limits)
        trial,_=timing_run(dec,rows,width,pad,e222,strict=True)
        times=[]
        gates=[]
        for attempt in range(1+limits["repeated_shapes"]):
            guard(started,limits)
            trial,elapsed=timing_run(dec,rows,width,pad,e222)
            numerical=numeric_pool([trial[-1]],e222,cfg["batch"]*t)
            gates.append(pool_pass(numerical) and all(
                z["live_numerical_gate_passed"] for x in trial[-1]["by_fixed_site"].values() for z in x.values()))
            if attempt:
                times.append(elapsed)
        receipts[str(width)]={"paired_no_hook_raw_exact":True,"numeric_pass_each_warmed_attempt":gates,
                              "scalar_metrics":numerical}
        safe[str(width)]={"complete_suite":times}
        min_gate=min_gate and all(gates)
        require(max(peaks(dec.torch).values())<=limits["allocator_cap_bytes"],"generated E225 allocator cap missed")
    # Count and time a complete role-sized write with generated scalar rows.
    original,edits,numerics=trial
    fake_shapes={**numerics,"width":width,"batch_index":0}
    io=a.work/"generated-write-trial.json"
    hold=monotonic()
    n=source["rows"]
    write(io,{"original":{k:[dict(v[i%len(v)],id=i) for i in range(n)] for k,v in original.items()},
              "patched":{site:{arm:{m:[dict(z[i%len(z)],id=i) for i in range(n)] for m,z in batch.items()}
                        for arm,batch in per.items()} for site,per in edits.items()},
              "batched_numeric":[fake_shapes for _ in range(source["b8_batches_per_mode"])]},sync=True)
    flush=monotonic()-hold
    io.unlink()
    peak=peaks(dec.torch)
    # The same model is reused after preflight. Counting load and an equal
    # unload overhead again makes the projection conservative.
    d={"untouched":{"load_s":load,"unload_s":load,"flush_s":flush,"peak":peak,"seconds_by_shape_mode":safe}}
    expect=projection(d,monotonic()-started,shapes,limits,1)
    return {**expect,"go":expect["go"] and min_gate,"numeric_go":min_gate,
            "held_wire_opened":False,"scorer_roles_available":False,"limits":limits,
            "width_receipts":receipts,"warm_seconds_by_width":safe}


def native(dec,pad,args,cfg,source,e222,lock,start):
    limits=lock["limits"]
    wire=checked(args.held,source["held_wire_sha256"])
    vocab=read(args.model_root/"model"/"config.json")["vocab_size"]
    bins=validate_distal_wire(wire,source,cfg,vocab)
    original={m:[] for m in MODES}
    edits={site:{arm:{m:[] for m in ACTIVE} for arm in ARMS} for site in SITES}
    updates=[]
    for width,rows in bins.items():
        for i in range(0,len(rows),cfg["batch"]):
            guard(start,limits)
            block=rows[i:i+cfg["batch"]]
            (plain,patched,val),timing=timing_run(dec,block,width,pad,e222)
            require(max(peaks(dec.torch).values())<=limits["allocator_cap_bytes"],"live allocator cap missed")
            updates.append({**val,"width":width,"batch_index":len(updates),"seconds":timing})
            for m in MODES:
                original[m].extend(dict(z,id=item["id"]) for z,item in zip(plain[m],block,strict=True))
            for site in SITES:
                for arm in ARMS:
                    for m in ACTIVE:
                        edits[site][arm][m].extend(dict(z,id=item["id"]) for z,item in zip(patched[site][arm][m],block,strict=True))
    all_rows=list(original.values())+[r for x in edits.values() for v in x.values() for r in v.values()]
    for g in all_rows:
        g.sort(key=lambda x:x["id"])
        require([item["id"] for item in g]==list(range(source["rows"])),"exact native word roster changed")
    require(len(updates)==source["b8_batches_per_mode"],"E225 native physical batch denominator differs")
    return original,edits,updates,numeric_pool(updates,e222,source["target_tokens"])


def run(a):
    import torch
    cfg,_,e214,source,base,models,e222,lock=configure()
    started=monotonic()
    a.work.mkdir(mode=0o700)
    terminal=a.work/"terminal.json"
    stage="generated_e222_dependency"
    try:
        e222_auth=check_e222(a.e222_receipt,a.e222_pin,cfg,e214,source,e222,lock)
        stage="generated_before_wire"
        observed=runtime(torch,a.model_root,cfg,base)
        with torch.inference_mode():
            dec,pad,meta,load=opened(a,lock["model"],cfg,models)
            controls=generated(dec,pad,load,a,cfg,source,e222,lock,started)
            adm=write(a.work/"generated-admission.json",{"study":lock["study"],**controls,**e222_auth},sync=True)
            if not controls["go"]:
                write(terminal,{"status":"generated-admission-stop","held_wire_opened":False,
                               "admission_sha256":adm,"grade_ready":False},sync=True)
                raise SystemExit(2)
            stage="native_numeric_and_parity"
            original,edits,by_batch,pooled=native(dec,pad,a,cfg,source,e222,lock,started)
            guard(started,lock["limits"])
            if not pool_pass(pooled):
                detail=write(a.work/"numerical-stop.json",{"study":lock["study"],"semantic_roles_available":False,
                        "pooled":pooled,"batches":len(by_batch),"known_full_nop_raw_comparisons":
                        sum(x["raw_noop_bit_comparisons"] for x in by_batch)},sync=True)
                write(terminal,{"status":"native-pooled-numerical-stop","held_wire_opened":True,"grade_ready":False,
                         "admission_sha256":adm,"count_only_stop_sha256":detail},sync=True)
                raise SystemExit(2)
            raw=write(a.work/"private-untouched.json",{"original":original,"patched":edits,"batched_numeric":by_batch,
                    "pooled_numeric":pooled,"adapter_sha256":meta["adapter_sha256"],"peak_device":peaks(torch)},sync=True)
            dec.stack.close()
            del dec
        seal=write(a.work/"score-seal.json",{"study":lock["study"],"checkpoint":lock["model"],"sites":list(SITES),
                   "protocol_sha256":sha(HERE/"PROTOCOL_E225.md"),"lock_sha256":sha(HERE/"E225_LOCK.json"),
                   "dependent_e222_sha256":a.e222_pin,"e200_score_seal_sha256":lock["e200_score_seal_sha256"],
                   "same_e214_exploratory_blind_wire_sha256":source["held_wire_sha256"],
                   "runtime":observed,"admission_sha256":adm,"private_untouched_sha256":raw,
                   "held_wire_opened_after_all_generated_gates":True,"native_pooled_gate_passed":True,
                   "scorer_roles_available":False,"persisted_hidden_or_vocab_vectors":False},sync=True)
        write(terminal,{"status":"score-sealed-awaiting-e200-parity","held_wire_opened":True,"grade_ready":True,
                   "score_seal_sha256":seal,"elapsed_seconds":monotonic()-started},sync=True)
        print("E225 sealed untouched blinded causal scalars",seal,flush=True)
    except (RuntimeError,ValueError,OSError):
        if not terminal.exists():
            write(terminal,{"status":stage+"-technical-stop","held_wire_opened":stage=="native_numeric_and_parity",
                            "roles_available":False,"grade_ready":False},sync=True)
        raise


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("model-root","work","held","e222-receipt"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--e222-pin",required=True)
    a=p.parse_args()
    import os
    os.umask(0o077)
    run(a)
