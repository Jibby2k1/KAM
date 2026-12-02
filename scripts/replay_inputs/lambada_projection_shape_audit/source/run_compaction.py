"""Benchmark preserving sparse key information while removing invisible query rows."""
from argparse import ArgumentParser
from math import fsum
from pathlib import Path
from time import monotonic

import numpy as np

from common import HERE, checked, digest, key, plan, read, require, validate_public, write
from compact import RESTRICTED, build_compact, support_audit
from distal_geometry import build
from geometry import Decoder as CompactDecoder, raw_equal
from legacy_runner import clear, peaks, runtime
from probe import full_fixture_rows, timing_rows
from runner import opened_model, setup_inputs, validate_distal_wire


DEVICE_LIMIT = 80 * 2**30
CLOSEOUT = 120
TIME_CAP = 22 * 60
BOOTSTRAP_SEED = 186237
DRAWS = 8192


def watchdog(start):
    require(monotonic() - start < TIME_CAP - CLOSEOUT, "E182 bounded runtime exceeded")


def operation(model, packed, rows, width, pad, mode, is_compact):
    if is_compact:
        return packed, build_compact(packed.torch, rows, pad, "cuda", mode), "full"
    return model, build(model.torch, rows, width, pad, "cuda"), mode


def measure(torch, model, packed, rows, width, pad, mode, is_compact):
    torch.cuda.synchronize()
    begin = monotonic()
    decoder, batch, active = operation(model, packed, rows, width, pad, mode, is_compact)
    decoder.evaluate(batch, active)
    torch.cuda.synchronize()
    return monotonic() - begin


def score_rows(counts, nll, hits):
    offset = 0
    losses = nll.cpu().tolist()
    bits = hits.cpu().tolist()
    out = []
    for count in counts:
        end = offset+count
        loss = fsum(losses[offset:end])
        hits_in_word = sum(bits[offset:end])
        out.append((loss,int(hits_in_word==count),hits_in_word))
        offset=end
    require(offset==len(losses),"Some target predictions were omitted")
    return out


def fidelity(torch, model, packed, physical, compressed, mode):
    a = model.logits(physical,mode)
    b = packed.logits(compressed,"full")
    require(a.dtype==b.dtype and a.shape==b.shape and bool(torch.isfinite(a).all() & torch.isfinite(b).all()),
            "Nonfinite or incomparable projections")
    an, ap = model.reduce(a,physical.gold)
    bn, bp = packed.reduce(b,compressed.gold)
    delta = (b.float()-a.float()).abs()
    raw_kind = torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    bits_different = (a.contiguous().view(raw_kind)!=b.contiguous().view(raw_kind))
    row_results = [
        score_rows(physical.counts,an,ap==physical.gold),
        score_rows(compressed.counts,bn,bp==compressed.gold),
    ]
    return {"coordinates":a.numel(), "different_raw_bits":int(bits_different.sum()),
            "sum_abs_logit_delta":float(delta.double().sum()), "max_abs_logit_delta":float(delta.max()),
            "argmax_label_disagreements": int((ap!=bp).sum()), "rows":row_results}


def generated(torch, model, packed, pad, device):
    rows=full_fixture_rows(188123)
    physical=build(torch,rows,64,pad,device)
    trace={}
    for mode in RESTRICTED:
        compact=build_compact(torch,rows,pad,device,mode)
        support_audit(physical,compact,rows,mode)
        data=fidelity(torch,model,packed,physical,compact,mode)
        before,after=data.pop("rows")
        error=max(abs(a[0]-b[0]) for a,b in zip(before,after,strict=True))
        require(error<=.125 and data["argmax_label_disagreements"]==0,
                "Generated compaction changes target decisions or leaves fidelity envelope")
        keys=physical.local_keys if mode=="local" else physical.restored_keys[mode]
        modified=physical.ids.clone()
        dead=physical.valid & ~keys
        modified[dead]=(modified[dead]%37)+100
        require(bool(dead.any()) and raw_equal(torch,model.logits(physical,mode),
                    model.logits(physical,mode,override=modified)), "Inaccessible original keys reached a target")
        trace[mode]={**data,"raw_exact_is_reported":True,"max_word_nll_delta":error,
                    "actual_mask_mutation_exact":True,"absolute_position_and_key_support_exact":True}
    wrong=build_compact(torch,rows,pad,device,"keep_a",renumber=True)
    right=build_compact(torch,rows,pad,device,"keep_a")
    require(not raw_equal(torch,packed.logits(wrong,"full"),packed.logits(right,"full")),
            "The generated rotary position control is insensitive")
    return trace


def loaders(args, cfg, pins, assignment):
    model,padding,_,loads=opened_model(args.model_root,assignment,cfg,pins)
    return model,CompactDecoder(model.torch,model.model,model.stack,model.precision),padding,loads


def generated_admission(args, cfg, source, pins, start):
    import torch

    shapes=validate_public(source,cfg)
    receipts={}
    main=0.
    for assignment in cfg["checkpoints"]:
        watchdog(start)
        code=key(assignment)
        model, comp, pad, load=loaders(args,cfg,pins,assignment)
        diagnostics=generated(torch,model,comp,pad,"cuda")
        times={}
        for j, shape in enumerate(shapes):
            width, targets=shape["ceiling"],shape["max_target_tokens"]
            rows=timing_rows([(width+1-targets,targets)]*8,174119+j)
            max_pair=0.
            for mode in RESTRICTED:
                # Warm two layouts, then measure the full interleaved timing and proof pass once.
                mode_start=monotonic()
                for variant in (False,True,True,False,False,True):
                    measure(torch,model,comp,rows,width,pad,mode,variant)
                a=build(torch,rows,width,pad,"cuda")
                b=build_compact(torch,rows,pad,"cuda",mode)
                support_audit(a,b,rows,mode)
                fidelity(torch,model,comp,a,b,mode)
                max_pair=max(max_pair,monotonic()-mode_start)
            times[str(width)]=max_pair
            size=(shape["rows"]+7)//8
            main+=len(RESTRICTED)*(size+1)*max_pair
        device=peaks(torch)
        require(max(device.values())<=DEVICE_LIMIT,"Generated device cap exceeded")
        model.stack.close()
        del model,comp,a,b
        unload=clear(torch)
        main+=load+unload
        receipts[code]={"load_s":load,"unload_s":unload,"peak":device,
                        "worst_shape_mode_s":times,"generated":diagnostics}
        print("E182 validated model execution",code,flush=True)
    elapsed=monotonic()-start
    projection=elapsed+1.2*main+CLOSEOUT
    return {"go":bool(projection<=TIME_CAP),"projection_s":projection,"spent_s":elapsed,
            "held_wire_opened":False,"predicted_main_s":main,"checkpoints":receipts}


def generated_rows_id(rows, results):
    return {r["id"]: v for r,v in zip(rows,results,strict=True)}


def summarize_quality(items, n, target_tokens):
    require(set(items)==set(range(n)),"Incomplete native paired scoring")
    outputs=np.asarray([items[i] for i in range(n)],dtype=np.float64)
    require(outputs.shape==(n,2,3) and np.isfinite(outputs).all(),"Unable to compare paired likelihood and decisions")
    deltas=outputs[:,1,:]-outputs[:,0,:]
    rng=np.random.default_rng(BOOTSTRAP_SEED+1)
    resampled=[]
    for _ in range(DRAWS//128):
        draw=rng.integers(0,n,size=(128,n))
        resampled.append(deltas[draw].mean(1))
    distribution=np.concatenate(resampled)
    acc_lo=float(np.quantile(distribution[:,1],.05))
    loss_hi=float(np.quantile(distribution[:,0],.95))
    return {"physical":{"word_nll":float(outputs[:,0,0].mean()), "word_accuracy":float(outputs[:,0,1].mean()),
                        "token_accuracy":float(outputs[:,0,2].sum()/target_tokens)},
            "compact":{"word_nll":float(outputs[:,1,0].mean()), "word_accuracy":float(outputs[:,1,1].mean()),
                       "token_accuracy":float(outputs[:,1,2].sum()/target_tokens)},
            "changed_word_correctness":int((deltas[:,1]!=0).sum()),
            "max_abs_word_nll_delta":float(np.abs(deltas[:,0]).max()),
            "mean_word_nll_delta":float(deltas[:,0].mean()),
            "mean_word_accuracy_delta":float(deltas[:,1].mean()),
            "word_accuracy_lower_95_one_sided":acc_lo,"word_nll_upper_95_one_sided":loss_hi,
            "practical_gate":bool(acc_lo>=-.01 and loss_hi<=.01)}


def summarize_time(timings):
    array=np.asarray(timings,dtype=np.float64)
    # Cross all checkpoints and restricted views using the same 50 batch draws.
    require(array.shape==(7,3,50,2) and bool((array>0).all()),"Paired batch timing is incomplete")
    speed=1-array[...,1]/array[...,0]
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    draws=[]
    for _ in range(DRAWS//128):
        draw=rng.integers(0,50,(128,50))
        draws.extend(np.median(speed[:,:,draw],axis=(0,1,3)).tolist())
    point=float(np.median(speed))
    return {"median_paired_reduction":point,"conditional_95":np.quantile(draws,(.025,.975)).tolist(),
            "physical_median_ms":float(np.median(array[...,0])*1000),
            "compact_median_ms":float(np.median(array[...,1])*1000)}


def native_run(args, cfg, wire, source, pins, started):
    import torch

    buckets=validate_distal_wire(wire,source,cfg,read(args.model_root/"model"/"config.json")["vocab_size"])
    require(sum((len(v)+7)//8 for v in buckets.values())==50,"Original B8 source grouping changed")
    all_times = []
    receipts={}
    for j, assignment in enumerate(cfg["checkpoints"]):
        watchdog(started)
        model, comp, pad, model_load=loaders(args,cfg,pins,assignment)
        modes = {}
        current = {m:[] for m in RESTRICTED}
        rho = {m:{} for m in RESTRICTED}
        memory = {m:{} for m in RESTRICTED}
        raw = {m:{"coordinates":0,"different_raw_bits":0,"sum_abs_logit_delta":0.,
                  "max_abs_logit_delta":0.,"argmax_label_disagreements":0} for m in RESTRICTED}
        global_peak=peaks(torch)
        native_widths=[]
        for width, group in buckets.items():
            for i in range(0,len(group),cfg["batch"]):
                watchdog(started)
                native_widths.append(width)
                rows=group[i:i+cfg["batch"]]
                for k, mode in enumerate(RESTRICTED):
                    a, b = False, True
                    if (j+k+i//8+width//32)%2:
                        a,b=b,a
                    for variant in (a,b):
                        measure(torch,model,comp,rows,width,pad,mode,variant)
                    observations={False:[],True:[]}
                    for variant in (a,b,b,a):
                        observations[variant].append(measure(torch,model,comp,rows,width,pad,mode,variant))
                    current[mode].append([float(np.median(observations[flag])) for flag in (False,True)])
                    physical=build(torch,rows,width,pad,"cuda")
                    shape=build_compact(torch,rows,pad,"cuda",mode)
                    result=fidelity(torch,model,comp,physical,shape,mode)
                    members=result.pop("rows")
                    rho[mode].update(generated_rows_id(rows,list(zip(*members,strict=True))))
                    for name, value in result.items():
                        if name=="max_abs_logit_delta":
                            raw[mode][name]=max(raw[mode][name],value)
                        else:
                            raw[mode][name]+=value
                    del physical,shape
                    if i==0:
                        observed=peaks(torch)
                        global_peak={k:max(observed[k],global_peak[k]) for k in global_peak}
                        compact_w=((max(len(r["target"])+(0 if mode=="local" else len(r[mode+"_key_positions"]))+31
                                        for r in rows)+7)//8)*8
                        local_memory={"compact_width":compact_w,"rows":len(rows)}
                        for variant in (a,b):
                            torch.cuda.synchronize()
                            current_alloc=torch.cuda.memory_allocated()
                            current_reserve=torch.cuda.memory_reserved()
                            torch.cuda.reset_peak_memory_stats()
                            measure(torch,model,comp,rows,width,pad,mode,variant)
                            part=peaks(torch)
                            global_peak={k:max(part[k],global_peak[k]) for k in global_peak}
                            local_memory["compact" if variant else "physical"]={
                                "incremental_allocated_bytes":part["allocated_bytes"]-current_alloc,
                                "incremental_reserved_bytes":part["reserved_bytes"]-current_reserve}
                        memory[mode][str(width)]=local_memory
                    observed=peaks(torch)
                    global_peak={k:max(observed[k],global_peak[k]) for k in global_peak}
                    require(max(global_peak.values())<=DEVICE_LIMIT,"Native allocator bound exceeded")
        for mode in RESTRICTED:
            totals=raw[mode]
            totals["mean_abs_logit_delta"]=totals.pop("sum_abs_logit_delta")/totals["coordinates"]
            stats=summarize_quality(rho[mode], cfg["rows"], source["target_tokens"])
            sample=np.asarray(current[mode])
            split={}
            for label, selection in (("width_le_96",np.asarray(native_widths)<=96),("width_gt_96",np.asarray(native_widths)>96)):
                sub=sample[selection]
                split[label]={"batches":len(sub),"median_ms":[float(x)*1000 for x in np.median(sub,axis=0)],
                              "median_paired_reduction":float(np.median(1-sub[:,1]/sub[:,0]))}
            modes[mode]={"fidelity":totals,"quality":stats,"times_by_padded_width_range":split,"incremental_peak_by_shape":memory[mode]}
        receipts[key(assignment)]={"model_load_s":model_load,"views":modes,"process_peak":global_peak}
        all_times.append([current[m] for m in RESTRICTED])
        model.stack.close()
        del model,comp
        clear(torch)
        print("E182 complete",key(assignment),flush=True)
    timed=summarize_time(all_times)
    views=[v for chapter in receipts.values() for v in chapter["views"].values()]
    bits=sum(v["fidelity"]["different_raw_bits"] for v in views)
    coordinates=sum(v["fidelity"]["coordinates"] for v in views)
    decisions=sum(v["fidelity"]["argmax_label_disagreements"] for v in views)
    passing_speed=bool(timed["median_paired_reduction"]>=.15 and timed["conditional_95"][0]>0)
    return {"timing":timed,"total_logit_bit_differences":bits,"total_logit_values":coordinates,
            "total_token_argmax_changes":decisions,"strict_exact_speed_pass":bool(bits==0 and passing_speed and decisions==0),
            "speed_gate":passing_speed,"all_practical_quality_gates":bool(all(v["quality"]["practical_gate"] for v in views)),
            "by_checkpoint":receipts,"private_values_returned":False,"elapsed_s":monotonic()-started}


def main(args):
    import torch

    started=monotonic()
    cfg=plan()
    source,base,pins=setup_inputs(cfg)
    require(digest(HERE/"COMPACTION_PROTOCOL.md")==args.design,"Compaction protocol changed")
    require(checked(HERE/"fixture-receipt.json",args.fixture)["all_pass"],"Generated CPU fixture required")
    args.work.mkdir(mode=0o700)
    device=runtime(torch,args.model_root,cfg,base)
    admission=generated_admission(args,cfg,source,pins,started)
    write(args.work/"admission.json",admission,sync=True)
    if not admission["go"]:
        write(args.work/"terminal.json",{"status":"generated-admission-stop","held_wire_opened":False},sync=True)
        return
    raw=checked(args.held,source["held_wire_sha256"])
    result=native_run(args,cfg,raw,source,pins,started)
    path=args.work/"aggregate.json"
    pin=write(path,{"study":"kam-e182-layout-compaction-v1","device":device,"aggregate":result,
                    "design_sha256":args.design,"source_receipt_sha256":cfg["source_receipt_sha256"],
                    "admission_sha256":digest(args.work/"admission.json"),"bootstrap":{"seed":BOOTSTRAP_SEED,"draws":DRAWS}},sync=True)
    write(args.work/"terminal.json",{"status":"sealed-complete","held_wire_opened":True,"aggregate_sha256":pin},sync=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for option in ("model-root","held","work"):
        parser.add_argument("--"+option,required=True,type=Path)
    parser.add_argument("--design",required=True)
    parser.add_argument("--fixture",required=True)
    main(parser.parse_args())
