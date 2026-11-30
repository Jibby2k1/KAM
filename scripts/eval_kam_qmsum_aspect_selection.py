#!/usr/bin/env python3
"""Test query-aspect coverage on long original QMSum meetings with distant spans."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, rank, stable
from eval_kam_longbench_multifield import BATCH, DEVICE, ReaderWorkload, document_ci, run
from eval_kam_longbench_qmsum import qmsum_grade
from eval_kam_qmsum_evidence_budget import ASSETS, CAP, CHUNK, INCLUDE, SOURCE, ranges
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL="kam-qmsum-overlength-aspect-coverage-v1"
ARMS=("head-tail","bm25","dense-additive","dense-coverage","oracle")
POLICIES=("flash",)
BATCHES_PER_SHARD=3
SHARDS=5
SETUP=ReaderWorkload("aspect",PROTOCOL,ASSETS,CAP,POLICIES,BATCHES_PER_SHARD,qmsum_grade)


def prepare(work, root, previous):
    from prepare_kam_long_sparse import load_locked_tokenizer

    source=work/SOURCE
    assert all(digest(work/name)==expected for name,expected in ASSETS.items())
    token,token_path=load_locked_tokenizer(root)
    template=read(work/"dataset2prompt.json")["qmsum"]
    old=read(previous)
    reserve=set(old["questions_per_meeting"])
    output=[]
    for meeting in (json.loads(line) for line in source.read_bytes().splitlines()):
        text,bounds=ranges(meeting["meeting_transcripts"])
        doc=stable(text)
        if doc in reserve or len(token.encode(text,add_special_tokens=False,verbose=False))<7680:
            continue
        for query in meeting["specific_query_list"]:
            spans=sorted((int(a),int(b)) for a,b in query["relevant_text_span"])
            if len(spans)<2 or any(b+2>=c for (_,b),(c,_) in zip(spans[:-1],spans[1:],strict=True)):
                continue
            assert all(0<=a<=b<len(bounds) for a,b in spans)
            q,gold=query["query"],query["answer"]
            rendered=template.format(context=text,input=q)
            prompt=token.apply_chat_template([{"role":"user","content":rendered}],
                                             add_generation_prompt=True,tokenize=False)
            origin=prompt.index(rendered)+rendered.index(text)
            assert prompt[origin:origin+len(text)]==text
            encoding=token(prompt,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            ids=encoding["input_ids"]
            if len(ids)+CAP<=8192:
                continue
            offset=encoding["offset_mapping"]
            internal=[i for i,(a,b) in enumerate(offset) if origin<=a<b<=origin+len(text)]
            lo,hi=internal[0],internal[-1]+1
            assert internal==list(range(lo,hi))
            pieces=[ids[a:a+CHUNK] for a in range(lo,hi-CHUNK+1,CHUNK)]
            observed=[bisect_right(bounds,(offset[i][0]+offset[i][1]-1)//2-origin) for i in internal]
            inside=np.asarray([[a<=turn<=b for turn in observed] for a,b in spans],dtype=np.int64)
            totals=inside.sum(axis=1)
            assert np.all(totals>0) and len(pieces)>INCLUDE
            payload=[inside[:,i*CHUNK:(i+1)*CHUNK].sum(axis=1).tolist() for i in range(len(pieces))]
            output.append({"id":stable(doc+q+gold),"doc":doc,"question":q,"answer":gold,
                "left":ids[:lo],"right":ids[hi:],"pieces":pieces,"orig_tokens":len(ids),
                "gold_tokens_per_span":totals.tolist(),"gold_by_piece":payload})
    output.sort(key=lambda r:stable(PROTOCOL+r["id"]))
    assert len(output)==59 and len({r["doc"] for r in output})==30
    full=work/"aspect-prepared.json"
    write_json(full,output)
    write_json(work/"aspect-prepared-lock.json",{"protocol":PROTOCOL,"raw_asset_sha256":digest(source),
       "tokenizer_sha256":digest(token_path),"source_prepared_sha256":digest(full),
       "reserved_meetings_sha256":digest(previous),"n":len(output),"meetings":len({r["doc"] for r in output}),
       "ids":[r["id"] for r in output]})


def split_aspects(query):
    chunks=[segment.strip() for segment in re.split(r"\band\b|\bthen\b|\bversus\b|[;?]",query,flags=re.I)
            if len(segment.split())>=3]
    if len(chunks)<2:
        terms=query.split()
        at=len(terms)//2
        if len(terms)>=8:
            chunks=[" ".join(terms[:at+1])," ".join(terms[at-1:])]
    return list(dict.fromkeys([query,*chunks[:3]]))


def greedy(scores,count):
    maxima=np.zeros(scores.shape[0])
    chosen=[]
    for _ in range(count):
        remaining=(np.maximum(maxima[:,None],scores)-maxima[:,None]).mean(axis=0)
        marginal=.75*remaining+.25*scores.mean(axis=0)/count
        marginal[chosen]=-np.inf
        best=int(marginal.argmax())
        maxima=np.maximum(maxima,scores[:,best])
        chosen.append(best)
    return sorted(chosen)


def freeze(work,root,assets,binding):
    import torch
    from eval_kam_scifact_verification import lock_encoder
    from prepare_kam_long_sparse import load_locked_tokenizer
    from run_kam_natural_feasibility import Encoder

    assert torch.cuda.get_device_name()==DEVICE
    lock=work/"aspect-prepared-lock.json"
    info=read(lock)
    raw=work/"aspect-prepared.json"
    assert info["source_prepared_sha256"]==digest(raw)
    cases=read(raw)
    assert [r["id"] for r in cases]==info["ids"]
    token,token_path=load_locked_tokenizer(root)
    assert digest(token_path)==info["tokenizer_sha256"]
    model,pin=lock_encoder(assets,binding)
    encoder=Encoder(model,batch=64)
    chunk_bank={}
    for record in cases:
        for item in record["pieces"]:
            value=tuple(item)
            if value not in chunk_bank:
                chunk_bank[value]=token.decode(item,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    began=perf_counter()
    matrix=encoder(list(chunk_bank.values()),"passage",max_length=512)
    torch.cuda.synchronize()
    indexing=perf_counter()-began
    row_id={r:i for i,r in enumerate(chunk_bank)}
    sep=token.encode("\n\n",add_special_tokens=False)
    numeric={}
    for i,record in enumerate(cases):
        seq=record["pieces"]
        whole=tuple(tuple(a) for a in seq)
        query=record["question"]
        total=np.asarray(record["gold_tokens_per_span"])
        gold=np.asarray(record["gold_by_piece"])
        assert len(seq)>INCLUDE and gold.shape==(len(seq),len(total))
        start=perf_counter()
        by_words=sorted(rank(query,[chunk_bank[k] for k in whole],limit=INCLUDE))
        bm_seconds=perf_counter()-start
        start=perf_counter()
        rows=torch.tensor([row_id[k] for k in whole],dtype=torch.long,device="cuda")
        local=matrix.index_select(0,rows)
        prompts=split_aspects(query)
        query_bank=encoder(prompts,"query",max_length=192)
        raw_score=(query_bank @ local.T).float().cpu().numpy()
        scale=np.maximum(np.ptp(raw_score,axis=1,keepdims=True),1e-8)
        normalized=(raw_score-raw_score.min(axis=1,keepdims=True))/scale
        common_seconds=perf_counter()-start
        start=perf_counter()
        additive=sorted(np.argsort(-normalized.mean(axis=0),kind="stable")[:INCLUDE].tolist())
        add_seconds=perf_counter()-start+common_seconds
        start=perf_counter()
        coverage=greedy(normalized,INCLUDE)
        cover_seconds=perf_counter()-start+common_seconds
        oracle=sorted(np.argsort(-(gold/total).mean(axis=1),kind="stable")[:INCLUDE].tolist())
        selected={"head-tail":[*range(INCLUDE//2),*range(len(seq)-INCLUDE//2,len(seq))],"bm25":by_words,
                  "dense-additive":additive,"dense-coverage":coverage,"oracle":oracle}
        methods={}
        for name,indices in selected.items():
            assert indices==sorted(set(indices)) and len(indices)==INCLUDE
            tick=perf_counter()
            merged=[*record["left"]]
            for offset,j in enumerate(indices):
                if offset:
                    merged.extend(sep)
                merged.extend(seq[j])
            merged.extend(record["right"])
            rendered=perf_counter()-tick
            assert len(merged)+CAP<8192
            covers=gold[indices].sum(axis=0)
            assert np.all(covers<=total)
            times={"bm25":bm_seconds,"dense-additive":add_seconds,"dense-coverage":cover_seconds}
            use=times.get(name,0.)
            methods[name]={"ids":merged,"tokens":len(merged),"coverage":(covers/total).tolist(),
                "selected":indices,"selector_seconds":None if i==0 else use+rendered}
        assert len({m["tokens"] for m in methods.values()})==1
        numeric[record["id"]]=record|{"methods":methods,"aspect_count":len(prompts)}
    common=sorted(numeric.values(),key=lambda row:(row["methods"]["bm25"]["tokens"],row["id"]))
    batches=[[r["id"] for r in common[i:i+BATCH]] for i in range(0,len(common),BATCH)]
    assert len(batches)==SHARDS*BATCHES_PER_SHARD
    out={}
    for name in ARMS:
        dest=work/name
        dest.mkdir(exist_ok=True)
        path=dest/"aspect-inputs.json"
        write_json(path,[{"id":r["id"],"ids":r["methods"][name]["ids"],"answers":[r["answer"]]} for r in common])
        scores=[]
        for row in common:
            m=row["methods"][name]
            scores.append({"id":row["id"],"document_sha256":row["doc"],"input_tokens":m["tokens"],
                "input_sha256":keyed(m["ids"]),"answer_sha256":keyed([row["answer"]]),
                "annotated_span_coverage":m["coverage"],"chunks":m["selected"],
                "selector_seconds":m["selector_seconds"],"original_tokens":row["orig_tokens"],
                "aspect_count":row["aspect_count"]})
        manifest=dest/"aspect-manifest.json"
        write_json(manifest,{"protocol":PROTOCOL,"layout":name,"assets":ASSETS,"tokenizer_sha256":digest(token_path),
            "inputs_sha256":digest(path),"policies":POLICIES,"adapter_sha256":{},"reserve_tokens":CAP,
            "batches_per_shard":BATCHES_PER_SHARD,"cases":scores,"batches":batches})
        out[name]=digest(manifest)
    write_json(work/"aspect-final-lock.json",{"protocol":PROTOCOL,"preparation_sha256":digest(lock),
         "source_sha256":info["raw_asset_sha256"],"arm_manifests":out,"encoder":pin,
         "unique_chunks":len(chunk_bank),"offline_index_seconds":indexing,"questions":len(common),"gpu":DEVICE})


def execute(work, root, source, checkpoints, shard, pilot):
    spec=read(work/"aspect-final-lock.json")
    assert spec["protocol"]==PROTOCOL
    for arm in ARMS[shard%len(ARMS):]+ARMS[:shard%len(ARMS)]:
        dest=work/arm
        assert digest(dest/"aspect-manifest.json")==spec["arm_manifests"][arm]
        run(dest,root,source,checkpoints,None,shard,pilot,config=SETUP)


def summary(work):
    final=work/"aspect-final-lock.json"
    locked=read(final)
    assert locked["protocol"]==PROTOCOL
    raw={final.stem:digest(final)}
    all_stats={}
    all_values={}
    all_cases=None
    for arm in ARMS:
        dest=work/arm
        path,pilot=dest/"aspect-manifest.json",dest/"aspect-pilot.json"
        assert digest(path)==locked["arm_manifests"][arm]
        spec,gate=read(path),read(pilot)
        assert spec["layout"]==arm and spec["protocol"]==gate["protocol"]==PROTOCOL
        assert gate["manifest_sha256"]==digest(path) and gate["audit"]=={"flash_reference_exact":True,"aligned_positions":True}
        raw[f"{arm}-manifest"]=digest(path)
        raw[f"{arm}-pilot"]=digest(pilot)
        results=[]
        for shard in range(SHARDS):
            src=dest/f"aspect-None-{shard}.json"
            rec=read(src)
            assert (rec["protocol"],rec["gpu"],rec["shard"],rec["seed"])==(PROTOCOL,DEVICE,shard,None)
            assert rec["manifest_sha256"]==digest(path) and rec["runtime"]==gate["runtime"]
            results.extend(rec["batches"])
            raw[f"{arm}-{shard}"]=digest(src)
        assert [b["ids"] for b in results]==spec["batches"]
        case_data=spec["cases"]
        assert [r["id"] for r in case_data]==[qid for batch in results for qid in batch["ids"]]
        identity=[(r["id"],r["document_sha256"]) for r in case_data]
        if all_cases is None:
            all_cases=identity
        assert all_cases==identity
        documents=np.array([r["document_sha256"] for r in case_data])
        q=np.array([r["rouge_l"] for b in results for r in b["modes"]["flash"]["outcomes"]])[None,:]
        c=np.array([np.mean(r["annotated_span_coverage"]) for r in case_data])[None,:]
        z=np.array([np.min(r["annotated_span_coverage"]) for r in case_data])[None,:]
        all_values[arm]={"rouge_l":q,"mean_span":c,"minimum_span":z}
        clocks=[b["modes"]["flash"]["first_seconds"] for b in results]
        by_id={r["id"]:r["selector_seconds"] for r in case_data}
        serial=[clock+sum(by_id[qid] for qid in batch["ids"]) for clock,batch in zip(clocks,results,strict=True)
                if all(by_id[qid] is not None for qid in batch["ids"])]
        all_stats[arm]={metric:document_ci(values,documents) for metric,values in all_values[arm].items()}|{
            "all_spans_nonzero":float((z>0).mean()),"all_spans_full":float((z==1).mean()),
            "reader_first_p50_p95_ms":(1000*np.quantile(clocks,(.5,.95))).tolist(),
            "serial_selection_plus_reader_p50_p95_ms":(1000*np.quantile(serial,(.5,.95))).tolist()}
    comparisons={}
    for left,right in (("dense-coverage","dense-additive"),("dense-coverage","bm25"),("oracle","dense-coverage")):
        comparisons[f"{left}-vs-{right}"]={key:document_ci(values-all_values[right][key],documents)
                                           for key,values in all_values[left].items()}
    contrast=comparisons["dense-coverage-vs-dense-additive"]
    coverage=contrast["minimum_span"]
    q=contrast["rouge_l"]
    return {"protocol":PROTOCOL,"raw_sha256":raw,"n":len(all_cases),"meetings":len(set(documents)),
        "metrics":all_stats,"paired":comparisons,"gate":{
            "minimum_span":coverage["mean"]>=.05 and coverage["ci95_document"][0]>0,
            "rouge_noninferior":q["ci95_document"][0]>=-.015}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="phase",required=True)
    for phase,fields in (("prepare",("work","root","previous")),("freeze",("work","root","assets","binding")),
                         ("test",("work","root","source","checkpoints")),("summary",("work","output"))):
        c=sub.add_parser(phase)
        for name in fields:
            c.add_argument(name,type=Path)
        if phase=="test":
            c.add_argument("--shard",type=int,required=True,choices=range(SHARDS))
            c.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    if args.phase=="prepare":
        prepare(args.work,args.root,args.previous)
    elif args.phase=="freeze":
        freeze(args.work,args.root,args.assets,args.binding)
    elif args.phase=="test":
        execute(args.work,args.root,args.source,args.checkpoints,args.shard,args.pilot)
    else:
        write_json(args.output,summary(args.work))
