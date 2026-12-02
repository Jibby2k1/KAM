"""Disentangle native DREAM minibatch companions from the physical row slot."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
STUDY = "kam-e395-dream-batch-fidelity-v1"
E384_STAGE = "651c0844223a40017d018e9a534ee7ee50874f57265d1a75d5a7af41c3ab28f9"
E384_POLICY = "79c388591b6bc526713d6d32a516cae144886aa77ee625f8e2e5b0283d68f049"
E384_INT = "1d9c72ce100a7da8b3e18b79383fcc2754799b4e819369cbeeaa76fe2256ca69"
TRACK = ("reference_action_mismatches","baseline_choice_mismatches","baseline_archived_bit_mismatches",
         "staged_archived_bit_mismatches","staged_baseline_bit_mismatches")
AMAX, MMAX = 1200, 80*1024**3


def need(condition, message):
    if not condition:
        raise ValueError(message)


def identity(row, mode):
    return row["ordinal"], mode


def permute(batch, target, new):
    result = list(batch)
    result[target], result[new] = result[new], result[target]
    return result


class Trace:
    def __init__(self, reader):
        self.reader = reader
        self.records = {}

    def timed(self, physical, width, mode):
        results = self.reader.timed(physical, width, mode)
        for i, row in enumerate(physical):
            self.records.setdefault(identity(row,mode), (width,tuple(physical),i))
        return results

    def exact(self, first, second):
        return self.reader.exact(first,second)


def stage_pass(reader, source, wire, policy, beta, radius, guard):
    grid = source.row_plan(wire[0],wire[1])
    all_rows = {"six": {}, "staged": {}}
    actions = {"six": {}, "staged": {}}
    traces = {name:Trace(reader) for name in all_rows}
    for low in range(0,source.QUESTIONS,source.WINDOW):
        ordinals=tuple(range(low,min(low+source.WINDOW,source.QUESTIONS)))
        order=("six","staged") if (low//source.WINDOW+wire[2])%2==0 else ("staged","six")
        for arm in order:
            guard()
            answered, picks, _ = source.evaluate(traces[arm],grid,arm,ordinals,policy,beta,radius)
            actions[arm].update(picks)
            for i,rows in answered.items():
                for mode,data in zip(source.LAYOUTS,rows):
                    all_rows[arm][i,mode]=data
    return all_rows, actions, {k:v.records for k,v in traces.items()}


def aligned_logits(source, rows):
    return {identity(r,r["mode"]):source.alignment(r["mode"],r["logits"]) for r in rows}


def hash_order(keys, purpose):
    return sorted(keys,key=lambda key:sha256(f"{STUDY}:{purpose}:{key[0]}:{key[1]}".encode()).digest())


def hidden_probe(torch, reader, source, key, placement):
    width,batch,index=placement
    need(identity(batch[index],key[1])==key,"target row lost")
    packed=reader.pack(batch,width)
    target=tuple(tensor[index].detach().cpu().clone() for tensor in packed)
    states=[]
    model=reader.model.model
    handles=[]
    def collect(_layer,_inputs,output):
        hidden=output[0] if isinstance(output,tuple) else output
        states.append(hidden[index,width-1].detach().cpu().clone())

    try:
        handles.append(model.embed_tokens.register_forward_hook(collect))
        handles.extend(layer.register_forward_hook(collect) for layer in model.layers)
        hidden=reader.model_hidden(packed)
    finally:
        for handle in handles:
            handle.remove()
    states.append(hidden[index,width-1].detach().cpu().clone())
    q=torch.full((len(batch),),width-1,device="cuda",dtype=torch.long)
    pos=torch.arange(len(batch),device="cuda")
    result=reader.project(hidden,pos,q,reference=False)[index].index_select(-1,reader.letters).float().tolist()
    need(len(states)==34 and len(result)==3 and all(isfinite(v) for v in result),"hidden capture shape changed")
    return target, tuple(states), source.alignment(key[1],result)


def bits(torch, a, b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def compare(torch, source, first, second):
    a, h, y = first
    b, g, z = second
    need(all(bits(torch,x,w) for x,w in zip(a,b,strict=True)),"aligned positions or input bytes differ")
    names= ("embedding",*(f"layer-{i:02d}" for i in range(1,33)),"last-hidden")
    difference=next((name for name,x,w in zip(names,h,g,strict=True) if not bits(torch,x,w)),None)
    score_changed=not source.exact_logits(y,z)
    return difference or ("choice-head-only" if score_changed else "exact"),score_changed


def capture_pairs(torch, reader, source, key, placements, logged):
    old_w,old_batch,old_i=placements["archived"]
    new_w,new_batch,new_i=placements["six"]
    need(old_w==new_w,"target row changed pinned width")
    places=placements|{"old-peers-new-slot":(old_w,permute(old_batch,old_i,new_i),new_i),
                      "new-peers-old-slot":(new_w,permute(new_batch,new_i,old_i),old_i)}
    observed={arm:hidden_probe(torch,reader,source,key,pos) for arm,pos in places.items()}
    need(all(source.exact_logits(observed[arm][2],score) for arm,score in logged.items()),
         "instrumented chosen row did not reproduce same-process score")
    pairs=(("archive-vs-window","archived","six"),
           ("same-companions-archive-slot","archived","old-peers-new-slot"),
           ("same-companions-window-slot","new-peers-old-slot","six"),
           ("same-old-slot-different-peers","archived","new-peers-old-slot"),
           ("same-new-slot-different-peers","old-peers-new-slot","six"))
    if "staged" in observed:
        pairs+=(("window-vs-staged","six","staged"),)
    return {name:compare(torch,source,observed[first],observed[second]) for name,first,second in pairs}


def run(args, torch, source, c, gpu, integer, reference):
    now=monotonic()
    e350,stock,base=c.inherit(args)
    common, engine, load, adapters=base.load_parent(args.e314)
    cfg=common.plan()
    engine.require_runtime(cfg,torch)
    assignment=base.assigned(cfg)
    names=tuple(common.model_key(row) for row in assignment)
    need(names==c.CHECKPOINTS and args.slot in (0,2),"fixed selection differs")
    prior, prior_pin=c.read_doc(args.e384_terminal,2**19,args.e384_terminal_sha256)
    need(prior["study"]==source.STUDY and prior["stage_manifest_sha256"]==E384_STAGE
         and prior["policy_sha256"]==E384_POLICY and prior["slot"]==args.slot and prior["reader"]==names[args.slot]
         and prior["physical_generated_admission_passes"] and not prior["all_prespecified_fidelity_checks_pass"],
         "E384 signed antecedent differs")
    receipt,_=c.read_doc(args.blind/"reader-receipt.json",65536,source.E361_LETTERS)
    c.validate_receipt(receipt,"letters",base.TOKENIZER_FILES)
    qualification,_=c.read_doc(args.source_qualification,65536,source.E361_QUAL)
    old=qualification["readers"][args.slot]
    coefficients,_=c.read_doc(args.policy,8192,E384_POLICY)
    need(tuple(coefficients["reader_names"])==names,"frozen policy model roster")
    beta=Fraction(coefficients["betas"][args.slot])
    radius=Fraction(coefficients["radius"])
    base.verify_tokenizer(args.model/"model",cfg["tokenizer_files"])
    model,tok,stack,actual=load.load_checkpoint(args.model,*assignment[args.slot])
    try:
        engine.authenticate_loaded(cfg,model,tok,actual,common.pins(cfg)[names[args.slot]])
        need(actual["adapter_sha256"]==old["adapter_sha256"] and source.digest(actual["model_fingerprints"].encode())
             ==old["model_fingerprints_sha256"],"frozen score model changed")
        reader=e350.reader_class(stock)(model,stack,tok,torch,adapters.mixed_precision,receipt["letter_token_ids"],base)
        memory=lambda:engine.memory(torch)
        torch.cuda.reset_peak_memory_stats()
        generated=gpu.generated(reader,stock,receipt,now,memory)
        need(generated["passed"] and 3*generated["projected_s"]-2*generated["setup_s"]+90<=AMAX,
             "generated three-arm bound closed")
        def guard():
            need(monotonic()-now<=AMAX and max(memory().values())<=MMAX,"E395 physical resource bound")
        wire,_=c.read_doc(args.blind/"blind-wire.json",c.MAX_WIRE,receipt["blind_wire_sha256"])
        c.validate_wire(wire,receipt,"letters",tok=tok)
        historical,_=c.read_doc(args.old_results/f"run-{args.slot:02d}"/"predictions.json",32*1024**2,old["predictions_sha256"])
        archived=aligned_logits(source,historical["rows"])
        trace=Trace(reader)
        global_rows,_=gpu.inference(trace,stock,wire,receipt,"letters",now,memory)
        replay=aligned_logits(source,global_rows)
        need(set(replay)==set(archived)==set(trace.records) and len(replay)==6*source.QUESTIONS,
             "same-batch original score geometry differs")
        rows,actions,stage_positions=stage_pass(reader,source,(c,wire,args.slot),integer,beta,radius,guard)
        six,sta=rows["six"], rows["staged"]
        need(set(six)==set(archived) and set(sta)<=set(six),"ready-window layout coverage differs")
        differs=lambda first,second: {key for key in first if not source.exact_logits(first[key],second[key])}
        baseline_changes=differs(six,archived)
        staged_changes=differs(sta,six)
        archived_global=differs(replay,archived)
        new={TRACK[2]:len(baseline_changes),TRACK[3]:len(differs(sta,archived)),TRACK[4]:len(staged_changes)}
        new[TRACK[0]]=new[TRACK[1]]=0
        for i in range(source.QUESTIONS):
            frozen=[archived[i,mode] for mode in source.LAYOUTS]
            expected=reference.act(lambda j:tuple(map(Fraction,frozen[j])),beta,radius)
            new[TRACK[0]]+=int(actions["staged"][i]!=expected)
            new[TRACK[1]]+=int(actions["six"][i]!=(source.fully_pooled(frozen),6))
        historical_counts={key:prior["fidelity_counts"][key] for key in TRACK}
        changed=baseline_changes|staged_changes
        match=historical_counts==new
        subset_counts={"changed":0,"control":0}
        last = {"changed":{}, "control":{}}
        if match and changed and not archived_global:
            stable=set(sta)-changed-differs(sta,archived)
            selected={ "changed":hash_order(changed,"difference")[:96], "control":hash_order(stable,"agreement")[:16]}
            for kind,items in selected.items():
                for key in items:
                    guard()
                    placements={"archived":trace.records[key],"six":stage_positions["six"][key]}
                    measured={"archived":replay[key],"six":six[key]}
                    if key in sta:
                        placements["staged"]=stage_positions["staged"][key]
                        measured["staged"]=sta[key]
                    comparisons=capture_pairs(torch,reader,source,key,placements,measured)
                    subset_counts[kind]+=1
                    for contrast,(layer,flag) in comparisons.items():
                        group=last[kind].setdefault(contrast,{"first_difference":Counter(),"score_changed":0})
                        group["first_difference"][layer]+=1
                        group["score_changed"]+=flag
        return {"study":STUDY,"stage_sha256":args.stage_sha256,"slot":args.slot,"reader":names[args.slot],
                "E384_terminal_sha256":prior_pin,"archive_source_qualification_sha256":source.E361_QUAL,
                "archived_aligned_triplets":len(archived),"global_replay_archived_triplet_bit_mismatches":len(archived_global),
                "registered_window_counts_reproduced":match,"original_window_counts":historical_counts,
                "new_window_counts":new,"unique_difference_cases":len(changed),"targeted_cases":subset_counts,
                "aligned_input_or_position_mismatches":0,"timing_claim":False,"diagnosis":last,
                "generated_gate_passed":True,"used_gold_labels":False,"no_per_row_results_written":True,
                "application_s":monotonic()-now,"peak":memory()}
    finally:
        stack.close()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("e384-stage","e384-terminal","e361","e350","e346","e334","e314","model","blind","source-qualification",
                 "old-results","policy","policy-source","reference-source","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("stage-sha256","e384-terminal-sha256"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--slot",type=int,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.e384_stage.resolve()))
    source=import_module("run_e384")
    need(Path(source.__file__).resolve()==args.e384_stage.resolve()/"run_e384.py","source module shadowed")
    source.ensure_stage(args.e384_stage,"E384_STAGE.sha256",E384_STAGE)
    source.ensure_stage(HERE,"E395_STAGE.sha256",args.stage_sha256)
    old=source.ensure_stage(args.e361,"E361_COMPUTE.sha256",source.E361_MANIFEST)
    c=source.checked_import(old,"common_e361")
    gpu=source.checked_import(old,"reader_e361")
    integer=source.checked_import(source.ensure_stage(args.policy_source,"E384_POLICY.sha256",E384_INT),"integer_stop_e384")
    ref=source.checked_import(source.ensure_stage(args.reference_source,"E371_STAGE.sha256",source.E371),"policy_e371")
    import torch

    raw=c.encode(run(args,torch,source,c,gpu,integer,ref))
    with args.output.open("xb") as output:
        output.write(raw)
    print(source.digest(raw))
