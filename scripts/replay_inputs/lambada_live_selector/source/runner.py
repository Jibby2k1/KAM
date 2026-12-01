"""E170 full mandatory and optionally bitwise-gated local LAMBADA inference."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, plan, read, require, validate_public, validate_wire, write
from geometry import Decoder
from legacy_runner import Budget, clear, generated_rows, guard, measured, peaks, projection, runtime
from probe import audit


def assignment_tag(entry):
    return f"{entry['seed']}-{entry['arm']}"


def model_setup(root, artifact_root, assignment, pins, cfg):
    import torch
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from kam_pretrained_adapters import mixed_precision

    start=monotonic()
    torch.cuda.reset_peak_memory_stats()
    tag=assignment_tag(assignment)
    info=pins[tag]
    require(info["checkpoint"]==f"scale-adapter-{tag}-1024.pt","Historical checkpoint path identity differs")
    path=artifact_root/info["checkpoint"]
    require(digest(path)==info["checkpoint_sha256"],"Wrong sealed scaled checkpoint bytes")
    data=torch.load(path,map_location="cpu",weights_only=True)
    identity=data["identity"]
    require(data["step"]==1024 and tuple(identity["layers"])==(7,15,23,31) and
            identity["seed"]==assignment["seed"] and identity["arm"]==assignment["arm"] and
            {**identity,"layers":list(identity["layers"])}==info["fit_identity"],
            "Scaled checkpoint is not the selected original fit")
    require(fingerprint(data["adapter"])==info["state_sha256"],"Serialized adapter state differs")
    model,tok=load_registered_model(root)
    stack=LiveTokenStack(model,assignment["seed"],assignment["arm"])
    stack.modules.load_state_dict(data["adapter"],strict=True)
    stack.modules.eval()
    expected_sparse=assignment["arm"]=="top4-linear"
    require(model.config.model_type=="llama" and model.config._attn_implementation=="sdpa" and
            model.config.max_position_embeddings==cfg["context_native_limit"] and model.dtype==torch.bfloat16 and
            not model.training and tok.pad_token_id is not None and tuple(layers_for(model))==tuple(identity["layers"]) and
            stack.active and len(stack.handles)==len(stack.modules)==4 and
            all(bool(a.sparse.item())==expected_sparse and not bool(a.silu.item()) for a in stack.modules) and
            sum(p.numel() for p in stack.modules.parameters())==2_170_880 and
            fingerprint(stack.modules.state_dict())==info["state_sha256"],
            "Loaded model, selector flags or exact saved parameters mismatch")
    torch.cuda.synchronize()
    return Decoder(torch,model,stack,mixed_precision),tok.pad_token_id,monotonic()-start


def io_trial(work,rows,tag,modes):
    data={mode:[{"id":i,"target_tokens":7,"context_tokens":128,"word_nll":12.123456789,
                 "greedy_word":0,"greedy_tokens":0} for i in range(rows)] for mode in modes}
    p=work/"generated-io-test.json"
    start=monotonic()
    write(p,{"checkpoint":tag,"by_mode":data},sync=True)
    p.unlink()
    return monotonic()-start


def projected(submitted,spent,shapes,limits,n,modes):
    # Original E164 resident scoring projection, omitting formally inactive optional calls.
    selected={
        tag:{**run,"seconds_by_shape_mode":{
            width:{mode: per_shape[mode] for mode in modes}
            for width,per_shape in run["seconds_by_shape_mode"].items()
        }}
        for tag,run in submitted.items()
    }
    return projection(selected,spent,shapes,limits,n)


def gates(cases,spent,shapes,cfg):
    limits=cfg["timing"]
    n=len(cfg["checkpoints"])
    require(len(cases)==n,"Unmatched preflight checkpoint roster")
    all_local=cfg["optional_last32"] and all(r["generated"]["local_passed"] for r in cases.values())
    base=projected(cases,spent,shapes,limits,n,("full",))
    joint=projected(cases,spent,shapes,limits,n,("full","local")) if all_local else None
    add_local=joint is not None and base["go"] and joint["go"]
    modes=["full","local"] if add_local else ["full"]
    return {"go":base["go"],"modes":modes,"full_projection":base,"joint_projection":joint,
            "all_original_checkpoints_passed_local_causal_gate":all_local,
            "optional_local_reason":("admitted" if add_local else
                                      "at_least_one_local_probe_missed" if not all_local else "resource_projection_missed"),
            "actual_generated_preflight_seconds":spent,"checkpoints":cases,
            "held_wire_read_before_admission":False,
            "max_time_s":limits["max_projected_s"],"max_memory_bytes":limits["allocator_cap_bytes"]}


def preflight(args,started,cfg,shapes,pins):
    import torch
    runnable={}
    limits=cfg["timing"]
    for number,assignment in enumerate(cfg["checkpoints"]):
        guard(started,limits)
        tag=assignment_tag(assignment)
        decoder,pad,load=model_setup(args.model_root,args.artifact_root,assignment,pins,cfg)
        tests=generated_rows([(17,1),(32,3),(35,4),(53,2)],cfg["canary"]["seed"])
        tested=audit(decoder,tests,pad,"cuda",cfg["canary"])
        require(tested["full_projection"]["logits_dtype"]=="torch.bfloat16",
                "Full inherited autocast did not use BF16 vocabulary logits")
        if tested["local_passed"] and tested["local_projection"]["logits_dtype"]!="torch.bfloat16":
            tested.update(local_passed=False,local_reason="unexpected_local_dtype")
        active=["full","local"] if tested["local_passed"] and cfg["optional_last32"] else ["full"]
        timings={}
        for index,shape in enumerate(shapes):
            width,targets=shape["ceiling"],shape["max_target_tokens"]
            rows=generated_rows([(width+1-targets,targets)]*cfg["batch"],cfg["canary"]["seed"]+1+index)
            observed={mode:[] for mode in active}
            for repeat in range(1+limits["repeated_shapes"]):
                for mode in (active if (number+index+repeat)%2==0 else active[::-1]):
                    guard(started,limits)
                    _,seconds=measured(decoder,rows,width,pad,mode,cfg)
                    if repeat:
                        observed[mode].append(seconds)
            timings[str(width)]=observed
        memory=peaks(torch)
        decoder.stack.close()
        del decoder
        unload=clear(torch)
        flush=io_trial(args.work,cfg["rows"],tag,active)
        runnable[tag]={"load_s":load,"unload_s":unload,"flush_s":flush,"peak":memory,
                       "seconds_by_shape_mode":timings,"generated":tested}
        print("E170 generated shape admission completed for",tag,flush=True)
    result=gates(runnable,monotonic()-started,shapes,cfg)
    write(args.work/"timing-admission.json",result,sync=True)
    return result


def score(args,started,cfg,source,panel,pins,modes):
    import torch
    vocab=read(args.model_root/"model"/"config.json")["vocab_size"]
    layout=validate_wire(panel,source,cfg,vocab)
    limits=cfg["timing"]
    seals={}
    for index,assignment in enumerate(cfg["checkpoints"]):
        guard(started,limits)
        tag=assignment_tag(assignment)
        decoder,pad,load=model_setup(args.model_root,args.artifact_root,assignment,pins,cfg)
        output={mode:[] for mode in modes}
        timing={mode:[] for mode in modes}
        n=0
        for width,rows in layout.items():
            for i in range(0,len(rows),cfg["batch"]):
                guard(started,limits)
                active=rows[i:i+cfg["batch"]]
                for mode in (modes if (n+index)%2==0 else modes[::-1]):
                    values,seconds=measured(decoder,active,width,pad,mode,cfg)
                    require(max(peaks(torch).values())<=limits["allocator_cap_bytes"],"Held memory cap exceeded")
                    output[mode].extend(dict(item,id=wire["id"]) for wire,item in zip(active,values,strict=True))
                    timing[mode].append(seconds)
                n+=1
        for rows in output.values():
            rows.sort(key=lambda item:item["id"])
            require([row["id"] for row in rows]==list(range(cfg["rows"])),"Missing original held rows")
        rec={"checkpoint":tag,"by_mode":output,"seconds_by_mode":{k:sum(v) for k,v in timing.items()},
             "batches_by_mode":{k:len(v) for k,v in timing.items()},"model_load_s":load,"peak":peaks(torch),
             "adapter_sha256":pins[tag]["checkpoint_sha256"],"adapter_state_sha256":pins[tag]["state_sha256"],
             "held_wire_sha256":source["held_wire_sha256"]}
        seals[tag]=write(args.work/f"private-{tag}.json",rec,sync=True)
        decoder.stack.close()
        del decoder
        clear(torch)
        print("E170 sealed scorer row pack for",tag,flush=True)
    return seals


def conditions(cfg,source,receipt):
    require(__debug__ and cfg["batch"]==8 and cfg["local_context"]==32 and
            cfg["modes"]==["full","local"] and cfg["rows"]==5153 and
            source["protocol_sha256"]==cfg["inherited_source_protocol_sha256"] and
            source["rows"]==cfg["rows"] and source["prepend_bos_token"] is False,
            "Original E164 batch, token, or local protocol changed")
    require(receipt["study"]==cfg["study"] and receipt["selected_checkpoint"]==1024 and
            {assignment_tag(x) for x in cfg["checkpoints"]}==receipt["checkpoints"].keys() and
            len(cfg["checkpoints"])==6 and
            digest(HERE/"geometry.py")==receipt["untouched_e164_reuse"]["geometry_source_sha256"] and
            digest(HERE/"common.py")==receipt["untouched_e164_reuse"]["common_source_sha256"],
            "Original selector roster or likelihood path changed")


def main(args):
    import torch
    started=monotonic()
    cfg=plan()
    require(digest(HERE/"PROTOCOL.md")==cfg["protocol_sha256"],"E170 protocol changed")
    source=checked(args.public,cfg["source_receipt_sha256"])
    receipt=checked(HERE/"selector-pins.json",cfg["historical_selector_pins_sha256"])
    conditions(cfg,source,receipt)
    cpu=checked(HERE/"local-fixture.json",cfg["cpu_generated_fixture_sha256"])
    require(cpu["private_wire_or_results_opened"] is False and cpu["gpu_invocations"]==0 and
            cpu["historical_checkpoint_pins_verified"]==6 and
            set(cpu["actual_original_live_module_tiny_cpu"])=={"soft-linear","top4-linear"} and
            all(s["local_passed"] for s in cpu["actual_original_live_module_tiny_cpu"].values()),
            "Original mask behavior lacks the sealed CPU gate")
    shapes=validate_public(source,cfg)
    pins=receipt["checkpoints"]
    args.work.mkdir(mode=0o700)
    terminal=args.work/"terminal.json"
    try:
        rt=runtime(torch,args.model_root,cfg,source)
        require(digest(args.artifact_root/"scale-input-lock.json")==receipt["scale_input_lock_sha256"] and
                digest(args.artifact_root/"scale-validation-selection.json")==receipt["scale_selection_sha256"],
                "Historical fit selection or data commitment changed")
        for tag,entry in pins.items():
            for part in ("training","validation","test"):
                kind="fit" if part=="training" else part
                require(digest(args.artifact_root/f"scale-{kind}-{tag}.json")==entry[f"{part}_sha256"],
                        "Historical checkpoint receipts differed")
        admit=preflight(args,started,cfg,shapes,pins)
    except Budget:
        write(terminal,{"status":"preflight-budget-stop","held_wire_opened":False},sync=True)
        return
    except (ValueError,RuntimeError,AssertionError,OSError):
        write(terminal,{"status":"preflight-execution-error","held_wire_opened":False},sync=True)
        raise
    admission_sha=digest(args.work/"timing-admission.json")
    if not admit["go"]:
        write(terminal,{"status":"preflight-gate-stop","held_wire_opened":False,
                        "timing_admission_sha256":admission_sha},sync=True)
        return
    try:
        # First read of the unchanged E164 held wire, only after both scope and budget freeze.
        held=checked(args.held,source["held_wire_sha256"])
        raw=score(args,started,cfg,source,held,pins,admit["modes"])
    except Budget:
        write(terminal,{"status":"held-budget-stop","held_wire_opened":True,"grade_ready":False},sync=True)
        return
    except (ValueError,RuntimeError,AssertionError,OSError):
        write(terminal,{"status":"held-execution-error","held_wire_opened":True,"grade_ready":False},sync=True)
        raise
    seal=write(args.work/"score-seal.json",{
        "study":cfg["study"],"model_scoring_complete":True,"raw_score_sha256":raw,
        "native_wire_sha256":source["held_wire_sha256"],"held_wire_opened_only_after_preflight":True,
        "source_receipt_sha256":cfg["source_receipt_sha256"],"plan_sha256":digest(HERE/"plan.json"),
        "checkpoint_pins_sha256":cfg["historical_selector_pins_sha256"],"admitted_modes":admit["modes"],
        "timing_admission_sha256":admission_sha,"runtime":rt,
    },sync=True)
    write(terminal,{"status":"sealed-complete","score_seal_sha256":seal,
                    "held_wire_opened":True,"elapsed_seconds":monotonic()-started},sync=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for option in ("model-root","artifact-root","work","public","held"):
        parser.add_argument("--"+option,type=Path,required=True)
    main(parser.parse_args())
