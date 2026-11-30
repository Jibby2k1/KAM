#!/usr/bin/env python3
"""Test native QMSum evidence selection at a matched 2,048-token budget."""

import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest, rank, stable
from eval_kam_longbench_multifield import BATCH, DEVICE, ReaderWorkload, document_ci, run
from eval_kam_longbench_qmsum import ASSETS as LONG_ASSETS, CAP, qmsum_grade
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-qmsum-native-annotated-budget-v1"
RELEASE = "55964a968e4b4c1c9da2434678f213f3b70c0c3d3cf609f5cd4ecd44cc8d2427"
SOURCE = "publisher-train.jsonl"
ASSETS = {name:value for name,value in LONG_ASSETS.items() if name!="data.zip"}|{SOURCE:RELEASE}
ARMS = ("full","head-tail","lexical","oracle")
BATCHES_PER_SHARD = 4
SHARDS = 6
CHUNK = 256
CAPACITY = 8192
INCLUDE = 8
QUESTIONS = 96
POLICIES = ("flash",)
SETUP = ReaderWorkload("annotated",PROTOCOL,ASSETS,CAP,POLICIES,BATCHES_PER_SHARD,qmsum_grade)


def ranges(turns):
    rendered, ends = [], []
    length = 0
    for row in turns:
        piece = f"{row['speaker']}: {row['content']}\n"
        rendered.append(piece)
        length += len(piece)
        ends.append(length)
    return "".join(rendered),ends


def layout(tokens, mask, spans, question, codec):
    hits = [sum(mask[a:b]) for a,b in spans]
    text = [codec.decode(tokens[a:b],skip_special_tokens=False,clean_up_tokenization_spaces=False) for a,b in spans]
    lexical = sorted(rank(question,text,limit=INCLUDE))
    oracle = sorted(sorted(range(len(spans)),key=lambda i:(-hits[i],i))[:INCLUDE])
    head_tail = [*range(INCLUDE//2),*range(len(spans)-INCLUDE//2,len(spans))]
    layouts={"lexical":lexical,"oracle":oracle,"head-tail":head_tail}
    assert all(len(sel)==len(set(sel))==INCLUDE for sel in layouts.values())
    return layouts,hits


def freeze(work, tokenizer_root):
    from prepare_kam_long_sparse import load_locked_tokenizer

    assert all(digest(work/name)==value for name,value in ASSETS.items())
    assert read(work/"dataset2maxlen.json")["qmsum"]==CAP
    template=read(work/"dataset2prompt.json")["qmsum"]
    codec,token_path=load_locked_tokenizer(tokenizer_root)
    separator=codec.encode("\n\n",add_special_tokens=False)
    assert separator
    source=[json.loads(line) for line in (work/SOURCE).read_bytes().splitlines()]
    assert len(source)==162
    pools=[]
    for meeting in source:
        transcript,ends=ranges(meeting["meeting_transcripts"])
        doc=stable(transcript)
        pool=[]
        for q in meeting["specific_query_list"]:
            query,gold = q["query"],q["answer"]
            formatted=template.format(context=transcript,input=query)
            rendered=codec.apply_chat_template([{"role":"user","content":formatted}],tokenize=False,
                                              add_generation_prompt=True)
            origin=rendered.index(formatted)+formatted.index(transcript)
            assert rendered[origin:origin+len(transcript)]==transcript
            encoded=codec(rendered,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            ids=encoded["input_ids"]
            if not 4096<len(ids)+CAP<=CAPACITY:
                continue
            offsets=encoded["offset_mapping"]
            inside=[k for k,(a,b) in enumerate(offsets) if origin<=a<b<=origin+len(transcript)]
            assert inside==list(range(inside[0],inside[-1]+1))
            lo,hi=inside[0],inside[-1]+1
            intervals=[(int(a),int(b)) for a,b in q["relevant_text_span"]]
            assert intervals and all(0<=a<=b<len(ends) for a,b in intervals)
            gold_turns={i for a,b in intervals for i in range(a,b+1)}
            witness=[False]*len(ids)
            for k in inside:
                center=(offsets[k][0]+offsets[k][1]-1)//2-origin
                turn=bisect_right(ends,center)
                witness[k]=turn in gold_turns
            starts=list(range(lo,hi-CHUNK+1,CHUNK))
            assert len(starts)>INCLUDE
            spans=[(a,a+CHUNK) for a in starts]
            methods,hits=layout(ids,witness,spans,query,codec)
            scores={"full":sum(witness)}
            prompts={"full":ids}
            for arm,chunks in methods.items():
                combined=[]
                for i,index in enumerate(chunks):
                    a,b=spans[index]
                    if i:
                        combined.extend(separator)
                    combined.extend(ids[a:b])
                assert len(combined)==INCLUDE*CHUNK+(INCLUDE-1)*len(separator)
                prompts[arm]=ids[:lo]+combined+ids[hi:]
                scores[arm]=sum(hits[i] for i in chunks)
            assert sum(witness)>0 and scores["full"]>=scores["oracle"]>=max(scores["lexical"],scores["head-tail"])
            assert len({len(prompts[arm]) for arm in methods})==1
            identifier=stable(doc+query+gold)
            pool.append({"id":identifier,"doc":doc,"answers":[gold],"inputs":prompts,"evidence":scores,
                         "gold_turns":len(gold_turns),"chosen":methods,"usable_chunks":len(spans)})
        if pool:
            pool.sort(key=lambda row:stable(PROTOCOL+row["id"]))
            pools.append((doc,pool))

    pools.sort(key=lambda row:stable(PROTOCOL+row[0]))
    entries=[]
    for index in range(max(len(pool) for _,pool in pools)):
        for _,pool in pools:
            if index<len(pool) and len(entries)<QUESTIONS:
                entries.append(pool[index])
    assert len(entries)==QUESTIONS and len({r["id"] for r in entries})==QUESTIONS
    assert len({r["doc"] for r in entries})>=16
    common=sorted(entries,key=lambda row:(len(row["inputs"]["full"]),row["id"]))
    batches=[[r["id"] for r in common[i:i+BATCH]] for i in range(0,len(common),BATCH)]
    assert len(batches)==SHARDS*BATCHES_PER_SHARD
    for arm in ARMS:
        dest=work/arm
        dest.mkdir(exist_ok=True)
        data = [{"id":r["id"],"ids":r["inputs"][arm],"answers":r["answers"]} for r in common]
        path=dest/"annotated-inputs.json"
        write_json(path,data)
        cases=[{"id":r["id"],"document_sha256":r["doc"],"input_sha256":keyed(r["inputs"][arm]),
                  "input_tokens":len(r["inputs"][arm]),"answer_sha256":keyed(r["answers"]),
                  "annotated_tokens_retained":r["evidence"][arm],"annotated_tokens":r["evidence"]["full"],
                  "annotated_turns":r["gold_turns"],"chosen_chunk_indices":r["chosen"].get(arm),
                  "usable_chunks":r["usable_chunks"]} for r in common]
        write_json(dest/"annotated-manifest.json",{"protocol":PROTOCOL,"dataset":"QMSum original train",
            "layout":arm,"assets":ASSETS,"tokenizer_sha256":digest(token_path),"adapter_sha256":{},
            "reserve_tokens":CAP,"input_budget":INCLUDE*CHUNK,"inputs_sha256":digest(path),
            "policies":POLICIES,"batches_per_shard":BATCHES_PER_SHARD,"cases":cases,"batches":batches})
    write_json(work/"comparison-lock.json",{"protocol":PROTOCOL,"checkpoints":"registered untouched Llama",
        "arm_manifests":{arm:digest(work/arm/"annotated-manifest.json") for arm in ARMS},
        "source_sha256":RELEASE,"questions":len(common),"meetings":len({r["doc"] for r in common}),
        "eligible_source_meetings":len(pools),"questions_per_meeting":dict(Counter(r["doc"] for r in common))})


def execute(work, root, source, checkpoints, shard, pilot):
    lock=read(work/"comparison-lock.json")
    assert lock["protocol"]==PROTOCOL
    for arm in ARMS[shard%len(ARMS):]+ARMS[:shard%len(ARMS)]:
        dest=work/arm
        assert digest(dest/"annotated-manifest.json")==lock["arm_manifests"][arm]
        run(dest,root,source,checkpoints,None,shard,pilot,config=SETUP)


def summarize(work):
    lock=work/"comparison-lock.json"
    spec=read(lock)
    assert spec["protocol"]==PROTOCOL
    by_arm,seen,audit,raw={},{},set(),{lock.stem:digest(lock)}
    for arm in ARMS:
        dest=work/arm
        manifest,pilot=dest/"annotated-manifest.json",dest/"annotated-pilot.json"
        assert digest(manifest)==spec["arm_manifests"][arm]
        meta,gate=read(manifest),read(pilot)
        assert meta["layout"]==arm and gate["audit"]=={"flash_reference_exact":True,"aligned_positions":True}
        assert gate["manifest_sha256"]==digest(manifest) and gate["adapter_sha256"] is None
        audit.add(tuple(sorted(gate["runtime"].items())))
        merged=[]
        raw[f"{arm}-manifest"]=digest(manifest)
        raw[f"{arm}-pilot"]=digest(pilot)
        for shard in range(SHARDS):
            path=dest/f"annotated-None-{shard}.json"
            run=read(path)
            assert (run["protocol"],run["gpu"],run["seed"],run["shard"])==(PROTOCOL,DEVICE,None,shard)
            assert run["runtime"]==gate["runtime"] and run["versions"]==gate["versions"]
            assert run["manifest_sha256"]==digest(manifest) and run["adapter_sha256"] is None
            raw[f"{arm}-{shard}"]=digest(path)
            merged.extend(run["batches"])
        assert [b["ids"] for b in merged]==meta["batches"]
        index=[i for b in merged for i in b["ids"]]
        assert index==[r["id"] for r in meta["cases"]]
        seen[arm]=(index,[r["document_sha256"] for r in meta["cases"]])
        by_arm[arm]=(meta["cases"],[x["modes"]["flash"] for x in merged])
    assert len(audit)==1 and all(row==seen["full"] for row in seen.values())
    ids,documents=seen["full"]
    documents=np.asarray(documents)
    quality={}
    time={}
    values={}
    for arm,(rows,batches) in by_arm.items():
        outcomes=[r for b in batches for r in b["outcomes"]]
        values[arm]=np.array([r["rouge_l"] for r in outcomes])
        coverage=np.array([r["annotated_tokens_retained"]/r["annotated_tokens"] for r in rows])
        quality[arm]={"rouge_l":document_ci(values[arm][None,:],documents),
            "gold_token_coverage":document_ci(coverage[None,:],documents),
            "full_gold_coverage":float(np.mean(coverage==1)),"cap":float(np.mean([r["count"]==CAP for r in outcomes])),
            "mean_input_tokens":float(np.mean([r["input_tokens"] for r in rows]))}
        time[arm]={key:np.quantile([b[key] for b in batches],(.5,.95)).tolist()
                   for key in ("first_seconds","generation_seconds","peak_bytes")}
    contrasts={f"{a}-vs-{b}":document_ci((values[a]-values[b])[None,:],documents) for a,b in (
        ("lexical","head-tail"),("lexical","full"),("oracle","full"),("oracle","lexical"))}
    measure=lambda arm:np.array([r["first_seconds"] for r in by_arm[arm][1]])
    paired_savings=1-measure("lexical")/measure("full")
    samples=np.random.default_rng(733553).integers(len(paired_savings),size=(10000,len(paired_savings)))
    speed={"median":float(np.median(paired_savings)),
           "batch_ci95":np.quantile(np.median(paired_savings[samples],axis=-1),(.025,.975)).tolist()}
    lex=contrasts["lexical-vs-head-tail"]
    robust=contrasts["lexical-vs-full"]
    return {"protocol":PROTOCOL,"raw_sha256":raw,"cases":len(ids),"meetings":len(set(documents)),
        "quality":quality,"time":time,"contrasts":contrasts,"lexical_vs_full_first_token_savings":speed,
        "gate":{"matched_budget_gain":lex["mean"]>=.02 and lex["ci95_document"][0]>0,
                "full_context_noninferiority":robust["ci95_document"][0]>=-.015,
                "speed":speed["median"]>=.35 and speed["batch_ci95"][0]>0}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    stages=parser.add_subparsers(dest="mode",required=True)
    for mode,fields in (("freeze",("work","tokenizer")),("run",("work","root","source","checkpoints")),
                        ("summary",("work","output"))):
        cmd=stages.add_parser(mode)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if mode=="run":
            cmd.add_argument("--shard",type=int,choices=range(SHARDS),required=True)
            cmd.add_argument("--pilot",action="store_true")
    a=parser.parse_args()
    if a.mode=="freeze":
        freeze(a.work,a.tokenizer)
    elif a.mode=="run":
        execute(a.work,a.root,a.source,a.checkpoints,a.shard,a.pilot)
    else:
        write_json(a.output,summarize(a.work))
