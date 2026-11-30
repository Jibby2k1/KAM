#!/usr/bin/env python3
"""Freeze and evaluate the complete LongBench QMSum generation panel."""

import argparse
import ast
import json
from math import ceil
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_longbench_multifield import (
    BATCH, DEVICE, FILES, SEEDS, ReaderWorkload, document_ci, run,
)
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

DATASET = "qmsum"
PROTOCOL = "kam-longbench-qmsum-generation-prefill-v1"
CAP = 512
SHARDS = 10
BATCHES_PER_SHARD = 5
POLICIES = ("protected", "tail-8", "tail-256", "flash")
WHEEL = "rouge-1.0.1-py3-none-any.whl"
ASSETS = FILES|{WHEEL:"28d118536e8c774dc47d1d15ec266479b4dd0914c4672ce117d4002789bdc644"}


def qmsum_grade(work):
    source = work/"metrics.py"
    wheel = work/WHEEL
    assert digest(source) == ASSETS[source.name] and digest(wheel) == ASSETS[WHEEL]
    sys.path.insert(0,str(wheel))
    try:
        from rouge import Rouge
    finally:
        sys.path.pop(0)
    score = [node for node in ast.parse(source.read_bytes()).body
             if isinstance(node,ast.FunctionDef) and node.name=="rouge_score"]
    assert len(score)==1
    scope = {"Rouge":Rouge}
    exec(compile(ast.Module(body=score,type_ignores=[]),str(source),"exec"),scope)
    rouge = scope["rouge_score"]
    assert rouge("matched token test","matched token test")>.99999

    def measure(answer, references):
        return {"rouge_l":max(rouge(answer, gold) for gold in references)}

    return measure


CONFIG = ReaderWorkload("qmsum",PROTOCOL,ASSETS,CAP,POLICIES,BATCHES_PER_SHARD,qmsum_grade)


def retain_transcript_edges(ids, offsets, transcript_start, transcript_end, capacity):
    """Remove only a central token interval strictly inside the transcript."""
    removed = max(0,len(ids)-capacity)
    if not removed:
        return ids,None
    valid = [i for i,(start,end) in enumerate(offsets)
             if transcript_start<=start<end<=transcript_end]
    left, right = valid[0],valid[-1]+1
    assert removed+2 <= right-left
    start = left + (right-left-removed)//2
    stop = start+removed
    assert left<start<stop<right
    assert all(transcript_start<=a<=b<=transcript_end for a,b in offsets[start:stop])
    out = ids[:start]+ids[stop:]
    assert len(out)==capacity
    return out,[start,stop]


def freeze(work, root, adapter_lock):
    from prepare_kam_long_sparse import load_locked_tokenizer

    assert all(digest(work/name)==value for name,value in ASSETS.items())
    assert read(work/"dataset2maxlen.json")[DATASET]==CAP
    template = read(work/"dataset2prompt.json")[DATASET]
    codec, token_path = load_locked_tokenizer(root)
    with ZipFile(work/"data.zip") as archive:
        rows = [json.loads(line) for line in archive.read(f"data/{DATASET}.jsonl").splitlines()]
    cases=[]
    for row in rows:
        assert row["dataset"]==DATASET and row["language"]=="en"
        assert row["context"].strip() and row["input"].strip() and all(row["answers"])
        content = template.format(**row)
        serialized = codec.apply_chat_template([{"role":"user","content":content}],tokenize=False,
                                                add_generation_prompt=True)
        context_start = serialized.index(content)+content.index(row["context"])
        context_stop = context_start+len(row["context"])
        assert serialized[context_start:context_stop]==row["context"]
        encoded = codec(serialized,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        full_ids = encoded["input_ids"]
        ids, removed = retain_transcript_edges(full_ids,encoded["offset_mapping"],context_start,context_stop,8192-CAP)
        assert len(ids)>256 and len(ids)+CAP<=8192
        cases.append({"id":row["_id"],"document_sha256":stable(row["context"]),"input_tokens":len(ids),
                      "original_tokens":len(full_ids),"question_sha256":stable(row["input"]),
                      "removed":removed,"input_sha256":keyed(ids),"answer_sha256":keyed(row["answers"]),
                      "ids":ids,"answers":row["answers"]})
    assert len(cases)==len({r["id"] for r in cases})==200
    assert len({r["document_sha256"] for r in cases})==35
    all_cases=sorted(cases,key=lambda r:(bool(r["removed"]),r["input_tokens"],r["id"]))
    batches=[[r["id"] for r in all_cases[i:i+BATCH]] for i in range(0,len(all_cases),BATCH)]
    assert ceil(len(batches)/BATCHES_PER_SHARD)==SHARDS and all(len(b)==BATCH for b in batches)
    tokens=work/"qmsum-inputs.json"
    write_json(tokens,cases)
    write_json(work/"qmsum-manifest.json",{"protocol":PROTOCOL,"dataset":DATASET,"assets":ASSETS,
        "tokenizer_sha256":digest(token_path),"adapter_sha256":read(adapter_lock)["adapter_sha256"],
        "adapter_lock_sha256":digest(adapter_lock),"inputs_sha256":digest(tokens),"seeds":SEEDS,"policies":POLICIES,
        "batch_capacity":BATCH,"batches_per_shard":BATCHES_PER_SHARD,"reserve_tokens":CAP,
        "cases":[{k:v for k,v in row.items() if k not in ("ids","answers")} for row in all_cases],"batches":batches})


def summarize(work):
    lock=work/"qmsum-manifest.json"
    pilot=work/"qmsum-pilot.json"
    spec,gate=read(lock),read(pilot)
    assert spec["protocol"]==gate["protocol"]==PROTOCOL
    assert gate["audit"]=={"flash_reference_exact":True,"aligned_positions":True}
    assert gate["manifest_sha256"]==digest(lock)
    raw={lock.stem:digest(lock),pilot.stem:digest(pilot)}
    data={}
    for seed in (*SEEDS,None):
        result=[]
        for shard in range(SHARDS):
            path=work/f"qmsum-{seed}-{shard}.json"
            entry=read(path)
            assert (entry["protocol"],entry["seed"],entry["shard"],entry["gpu"])==(PROTOCOL,seed,shard,DEVICE)
            assert entry["adapter_sha256"]==spec["adapter_sha256"].get(str(seed))
            assert entry["manifest_sha256"]==digest(lock) and entry["runtime"]==gate["runtime"]
            assert entry["versions"]==gate["versions"]
            result.extend(entry["batches"])
            raw[path.stem]=digest(path)
        assert [r["ids"] for r in result]==spec["batches"]
        data[seed]=result
    cases={r["id"]:r for r in spec["cases"]}
    ids=[key for batch in spec["batches"] for key in batch]
    documents=np.array([cases[key]["document_sha256"] for key in ids])
    cropped=np.array([cases[key]["removed"] is not None for key in ids])
    order={}
    timings={}
    quality={}
    modes=(*POLICIES,"untouched-flash")
    for mode in modes:
        seeds=(None,) if mode=="untouched-flash" else SEEDS
        arm="flash" if mode=="untouched-flash" else mode
        order[mode]=[[batch["modes"][arm] for batch in data[seed]] for seed in seeds]
        timings[mode]={key:np.array([[b[key] for b in batches] for batches in order[mode]])
            for key in ("first_seconds","generation_seconds","peak_bytes")}
        quality[mode]={key:np.array([[p["count"]==CAP if key=="cap" else p[key] for batch in batches
                                      for p in batch["outcomes"]] for batches in order[mode]])
                       for key in ("rouge_l","count","empty","cap")}
    subset={}
    for name, keep in (("all",np.ones(len(ids),dtype=bool)),("untruncated",~cropped),("truncated",cropped)):
        assert keep.any()
        subset[name]={"questions":int(keep.sum()),"scores":{
            mode:{key:document_ci(values[:,keep],documents[keep]) for key,values in scores.items()}
            for mode,scores in quality.items()},
            "versus_adapted_flash":{mode:document_ci(
                (quality[mode]["rouge_l"]-quality["flash"]["rouge_l"])[:,keep],documents[keep])
                for mode in modes if mode!="flash"}}
    time_reports={}
    full_width = np.array([b["width"]>=8192 for b in data[SEEDS[0]]])
    for name, take in (("all",np.ones(len(full_width),dtype=bool)),("8K-bucket",full_width)):
        assert take.any()
        time_reports[name]={"batches":int(take.sum()),"absolutes":{
            mode:{k:np.quantile(v[:,take],(.5,.95)).tolist() for k,v in series.items()} for mode,series in timings.items()}}
        delta=1-timings["tail-256"]["first_seconds"][:,take]/timings["flash"]["first_seconds"][:,take]
        draws=np.random.default_rng(733469).integers(take.sum(),size=(10000,take.sum()))
        time_reports[name]["tail256_first_saving"]={"median":float(np.median(delta)),
            "batch_ci95":np.quantile(np.median(delta[:,draws],axis=(0,2)),(.025,.975)).tolist()}
    speed=time_reports["8K-bucket"]["tail256_first_saving"]
    return {"protocol":PROTOCOL,"raw_sha256":raw,"manifest_sha256":digest(lock),"subsets":subset,"time":time_reports,
            "gate":{"rouge_noninferiority":all(subset[name]["versus_adapted_flash"]["tail-256"]["ci95_document"][0]>=-.015
                                     for name in ("all","untruncated")),
                    "8k_first_latency":speed["median"]>=.05 and speed["batch_ci95"][0]>0}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    stages=p.add_subparsers(dest="mode",required=True)
    for mode,fields in (("freeze",("work","root","adapter_lock")),("run",("work","root","source","checkpoints")),
                        ("summary",("work","output"))):
        cmd=stages.add_parser(mode)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if mode=="run":
            cmd.add_argument("--seed",type=int,choices=SEEDS)
            cmd.add_argument("--shard",type=int,choices=range(SHARDS),required=True)
            cmd.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    if args.mode=="freeze":
        freeze(args.work,args.root,args.adapter_lock)
    elif args.mode=="run":
        assert not args.pilot or args.seed==SEEDS[0]
        run(args.work,args.root,args.source,args.checkpoints,args.seed,args.shard,args.pilot,config=CONFIG)
    else:
        write_json(args.output,summarize(args.work))
