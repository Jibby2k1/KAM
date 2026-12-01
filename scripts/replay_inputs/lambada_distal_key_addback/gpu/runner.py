"""E177 fixed-position add-back without the native target/sham role map."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, key, plan, read, require, validate_public, validate_wire, write
from distal_geometry import Decoder, MODES, PRIVATE_POS, build, valid_source_spans
from legacy_runner import Budget, clear, guard, model_setup, peaks, projection, runtime
from probe import audit, timing_rows


def opened_model(root, assignment, cfg, pins):
    original,pad,identity,load=model_setup(root,assignment,cfg,pins)
    return Decoder(original.torch,original.model,original.stack,original.precision),pad,identity,load


def symmetric_modes(index):
    mod=index%len(MODES)
    return MODES[mod:]+MODES[:mod]


def measured(decoder, rows, width, pad, mode):
    torch=decoder.torch
    torch.cuda.synchronize()
    started=monotonic()
    item=build(torch,rows,width,pad,"cuda")
    result=decoder.evaluate(item,mode)
    torch.cuda.synchronize()
    return result,monotonic()-started


def io_trial(work,rows,tag):
    x={m:[{"id":i,"target_tokens":7,"context_tokens":128,"word_nll":12.123456789,
           "greedy_word":0,"greedy_tokens":0} for i in range(rows)] for m in MODES}
    p=work/"generated-io-fixture.json"
    begin=monotonic()
    write(p,{"checkpoint":tag,"by_mode":x},sync=True)
    p.unlink()
    return monotonic()-begin


def preflight(args,started,cfg,shapes,pins):
    import torch
    limits=cfg["timing"]
    got={}
    for index,assignment in enumerate(cfg["checkpoints"]):
        guard(started,limits)
        tag=key(assignment)
        decoder,pad,_,load=opened_model(args.model_root,assignment,cfg,pins)
        check=audit(decoder,pad,"cuda",cfg["canary"])
        require(all(c["projection_dtype"]=="torch.bfloat16" for c in check["branches"].values()),
                "E164 BF16 decoder dtype changed")
        timing={}
        for s,shape in enumerate(shapes):
            w,t=shape["ceiling"],shape["max_target_tokens"]
            rows=timing_rows([(w+1-t,t)]*cfg["batch"],cfg["canary"]["seed"]+s+1)
            seconds={m:[] for m in MODES}
            for repeat in range(1+limits["repeated_shapes"]):
                for m in symmetric_modes(index+s+repeat):
                    guard(started,limits)
                    _,elapsed=measured(decoder,rows,w,pad,m)
                    if repeat:
                        seconds[m].append(elapsed)
            timing[str(w)]=seconds
        memory=peaks(torch)
        decoder.stack.close()
        del decoder
        unload=clear(torch)
        flush=io_trial(args.work,cfg["rows"],tag)
        got[tag]={"load_s":load,"unload_s":unload,"flush_s":flush,"peak":memory,
                  "seconds_by_shape_mode":timing,"generated":check}
        print("E177 generated branch admission",tag,flush=True)
    elapsed=monotonic()-started
    result=projection(got,elapsed,shapes,limits,len(cfg["checkpoints"]))
    detail={**result,"actual_generated_preflight_seconds":elapsed,"checkpoints":got,
            "held_wire_read_before_admission":False,"private_role_map_available":False,
            "modes":MODES,"max_time_s":limits["max_projected_s"],"max_memory_bytes":limits["allocator_cap_bytes"]}
    write(args.work/"timing-admission.json",detail,sync=True)
    return detail


def validate_distal_wire(wire,source,cfg,vocab):
    require(isinstance(wire,list) and all(isinstance(r,dict) and set(r)=={
        "id","context","target",*PRIVATE_POS.values()
    } for r in wire),"Blinded intervention wire contains unregistered fields")
    carrier=[{k:r[k] for k in ("id","context","target")} for r in wire]
    bins=validate_wire(carrier,source,cfg,vocab)
    for row in wire:
        valid_source_spans(row)
    require(sum(len(r["target"]) for r in wire)==source["target_tokens"] and
            Counter(str(len(r["target"])) for r in wire)==Counter(source["target_token_histogram"]) and
            all(len(r["context"])+len(r["target"])-1<=cfg["panel_max_physical_tokens"] for r in wire),
            "Source target denominator or panel width changed")
    return {width:[wire[r["id"]] for r in rows] for width,rows in bins.items()}


def actual(args,started,cfg,panel,pins,source):
    import torch
    model_meta=read(args.model_root/"model"/"config.json")
    buckets=validate_distal_wire(panel,source,cfg,model_meta["vocab_size"])
    limits=cfg["timing"]
    sealed={}
    for k,assignment in enumerate(cfg["checkpoints"]):
        guard(started,limits)
        tag=key(assignment)
        decoder,pad,meta,load=opened_model(args.model_root,assignment,cfg,pins)
        by_mode={m:[] for m in MODES}
        times={m:[] for m in MODES}
        n=0
        for width,rows in buckets.items():
            for i in range(0,len(rows),cfg["batch"]):
                active=rows[i:i+cfg["batch"]]
                for mode in symmetric_modes(n+k):
                    guard(started,limits)
                    output,duration=measured(decoder,active,width,pad,mode)
                    require(max(peaks(torch).values())<=limits["allocator_cap_bytes"],"Held allocated/reserved cap exceeded")
                    by_mode[mode].extend(dict(r,id=wire["id"]) for r,wire in zip(output,active,strict=True))
                    times[mode].append(duration)
                n+=1
        for rows in by_mode.values():
            rows.sort(key=lambda r:r["id"])
            require([r["id"] for r in rows]==list(range(cfg["rows"])),"Original sealed row IDs changed")
        sealed[tag]=write(args.work/f"private-{tag}.json",{
            "checkpoint":tag,"by_mode":by_mode,"seconds_by_mode":{m:sum(times[m]) for m in MODES},
            "batches_by_mode":{m:len(times[m]) for m in MODES},"model_load_s":load,"peak":peaks(torch),
            "adapter_sha256":meta["adapter_sha256"],"held_wire_sha256":source["held_wire_sha256"],
        },sync=True)
        decoder.stack.close()
        del decoder
        clear(torch)
        print("E177 sealed all four model conditions",tag,flush=True)
    return sealed


def setup_inputs(cfg):
    require(__debug__ and cfg["batch"]==8 and cfg["rows"]==384 and cfg["local_context"]==32 and
            cfg["panel_max_physical_tokens"]==256 and cfg["modes"]==list(MODES) and
            digest(HERE/"PROTOCOL.md")==cfg["protocol_sha256"],
            "Distal benchmark protocol or matching geometry changed")
    source=checked(HERE/"source-receipt.json",cfg["source_receipt_sha256"])
    design=checked(HERE/"source-protocol.json",cfg["source_protocol_sha256"])
    base=checked(HERE/"e164-base-source-receipt.json",cfg["e164_historical_source_receipt_sha256"])
    gates=design["untouched_primary_gates"]
    require(cfg["study"]==design["study"] and cfg["modes"]==design["modes"] and
            cfg["bucket_ceilings"]==design["width_ceilings"] and
            cfg["timing"]["max_projected_s"]==design["timing_gate"]["max_projected_seconds"] and
            cfg["timing"]["headroom"]==design["timing_gate"]["announced_headroom_factor"] and
            cfg["stats"]=={k:design[k] for k in cfg["stats"]} and
            gates["two_sided_95pct_paired_ci_lower_must_exceed_zero"] is True and
            cfg["decision"]=={"minimum_untouched_full_accuracy":gates["intact_accuracy_floor"],
                "long_context_gap":gates["local_minus_full_word_nll_minimum"],
                "target_gain":gates["local_minus_target_word_nll_minimum"],
                "target_specificity":gates["sham_minus_target_word_nll_minimum"],
                "recovered_fraction":gates["fraction_of_full_gap_recovered_minimum"]},
            "Add-back gates differ from the independent source lock")
    require(source["rows"]==source["groups"]==cfg["rows"] and source["rows"]>=cfg["minimum_components"] and
            source["input_context_le_32"]==0 and source["normalized_overlap_E164_rows"]==0 and
            source["normalized_overlap_E171_rows"]==0 and
            source["prior_e171_excluded_groups"]==design["excluded_e171_groups"] and
            source["qualified_groups"]==design["qualified_groups"] and
            source["remaining_unscored_eligible_groups"]==design["available_disjoint_groups"] and
            source["source_protocol_sha256"]==cfg["source_protocol_sha256"] and
            source["stack_tokenizer_file_pins"]==base["stack_tokenizer_file_pins"] and
            source["tokenizer_source_backend_roundtrip_exact"]==cfg["rows"] and
            source["independent_absolute_padded_position_checks"]==2*cfg["rows"] and
            source["source_outcome_or_model_score_files_opened"]==0 and
            source["within_16_token_bucket_and_equal_width"] and source["carriers_tokens_preserved"] and
            source["private_scorer_role_separate"],
            "Registered held roster has insufficient source independence, overlap or invalid geometry")
    require(all(s["ceiling"]<=cfg["panel_max_physical_tokens"] for s in validate_public(source,cfg)),
            "Admitted physical bucket exceeds registered source ceiling")
    require(digest(HERE/"checkpoints.json")==cfg["model"]["checkpoint_roster_sha256"] and
            cfg["model"]["checkpoint_roster_sha256"]==design["model_roster_sha256"] and
            digest(HERE/"selection.json")==cfg["model"]["selection_sha256"] and
            sorted({x[0] for x in cfg["checkpoints"] if x[0]})==design["matched_adapter_seeds"],
            "Historical E164 checkpoint pins changed")
    pins=read(HERE/"checkpoints.json")["models"]
    require(set(pins)=={key(t) for t in cfg["checkpoints"]},"Wrong six paired E164 assignments or untouched")
    return source,base,pins


def main(args):
    import torch
    started=monotonic()
    cfg=plan()
    source,base,pins=setup_inputs(cfg)
    fixture=checked(HERE/"local-fixture.json",cfg["cpu_fixture_sha256"])
    require(fixture["held_wire_or_role_map_opened"] is False and fixture["all_modes_passed"],
            "No frozen generated causal and grade fixture")
    shapes=validate_public(source,cfg)
    args.work.mkdir(mode=0o700)
    terminal=args.work/"terminal.json"
    try:
        obs=runtime(torch,args.model_root,cfg,base)
        admission=preflight(args,started,cfg,shapes,pins)
    except Budget:
        write(terminal,{"status":"preflight-budget-stop","held_wire_opened":False},sync=True)
        return
    except (ValueError,RuntimeError,AssertionError,OSError):
        write(terminal,{"status":"preflight-execution-error","held_wire_opened":False},sync=True)
        raise
    timing_sha=digest(args.work/"timing-admission.json")
    if not admission["go"]:
        write(terminal,{"status":"preflight-gate-stop","held_wire_opened":False,
                        "timing_admission_sha256":timing_sha},sync=True)
        return
    try:
        # The GPU process never receives the role/group map path.
        wire=checked(args.held,source["held_wire_sha256"])
        raw=actual(args,started,cfg,wire,pins,source)
    except Budget:
        write(terminal,{"status":"held-budget-stop","held_wire_opened":True,"grade_ready":False},sync=True)
        return
    except (ValueError,RuntimeError,AssertionError,OSError):
        write(terminal,{"status":"held-execution-error","held_wire_opened":True,"grade_ready":False},sync=True)
        raise
    seal=write(args.work/"score-seal.json",{
        "study":cfg["study"],"model_scoring_complete":True,"raw_score_sha256":raw,
        "modes":MODES,"held_wire_opened_only_after_preflight":True,
        "private_roles_unavailable_during_scoring":True,"native_wire_sha256":source["held_wire_sha256"],
        "source_receipt_sha256":cfg["source_receipt_sha256"],"plan_sha256":digest(HERE/"plan.json"),
        "timing_admission_sha256":timing_sha,"runtime":obs,
    },sync=True)
    write(terminal,{"status":"sealed-complete","score_seal_sha256":seal,
                    "held_wire_opened":True,"elapsed_seconds":monotonic()-started},sync=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("model-root","work","held"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
