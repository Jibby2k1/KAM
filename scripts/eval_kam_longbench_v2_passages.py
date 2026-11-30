#!/usr/bin/env python3
"""Compare question-conditioned source selection with an equal-width head-tail input."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log1p
from pathlib import Path
import re
from statistics import median
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_longbench_multifield import document_ci
from eval_kam_longbench_v2_matched import (
    CASES, CAP, MODES, ORDERS, PROTOCOL as READER, PUBLISHER_SHA256, RUNS, statistics,
)
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-longbench-v2-question-conditioned-passage-selection-v1"
CHUNK = 256
K1 = 1.2
B = .75
WORDS = re.compile(r"\b[^\W_]+\b")
STOP = set("and are but can could does for from had has have how into its may more most not "
           "only onto out our she some than that the their them then there these they this those "
           "through too use was were what when where which who why will with would you your".split())


def lexical_terms(text):
    return [q for q in WORDS.findall(text.casefold()) if len(q) >= 3 and q not in STOP]


def order_chunks(question, texts):
    query = Counter(lexical_terms(question))
    frequency, lengths = [], []
    for text in texts:
        all_terms = lexical_terms(text)
        terms = Counter(all_terms)
        frequency.append({term:terms[term] for term in query if terms[term]})
        lengths.append(len(all_terms))
    df = Counter(t for row in frequency for t in row)
    inverse = {term:log1p((len(texts)-n+.5)/(n+.5)) for term,n in df.items()}
    average = max(1.,sum(lengths)/len(lengths))
    scores=[]
    for words,n in zip(frequency,lengths,strict=True):
        scale=K1*(1-B+B*n/average)
        scores.append(sum(query[t]*inverse[t]*(K1+1)*f/(f+scale) for t,f in words.items()))
    return sorted(range(len(texts)),key=lambda i:(-scores[i],i)),bool(df)


def pick_chunks(chunks, order, marker, budget):
    left=budget
    selected={}
    for idx in order:
        overhead=len(marker) if selected else 0
        if left<=overhead:
            # Move just enough existing payload to fit a marker and one new token.
            trim=overhead+1-left
            old=next(k for k in reversed(selected) if selected[k]>trim)
            selected[old]-=trim
            left+=trim
        n=min(len(chunks[idx]),left-overhead)
        selected[idx]=n
        left-=n+overhead
        if left==0:
            break
    assert selected and left==0
    result=[]
    pieces=[]
    for idx,n in sorted(selected.items()):
        if result:
            result.extend(marker)
        result.extend(chunks[idx][:n])
        pieces.append([idx*CHUNK,idx*CHUNK+n])
    assert len(result)==budget and all(a[1]<=b[0] for a,b in zip(pieces,pieces[1:]))
    return result,pieces


def freeze(work,parent,root):
    from prepare_kam_long_sparse import load_locked_tokenizer

    source=parent/"publisher-data.json"
    assert digest(source)==PUBLISHER_SHA256
    lock=parent/"longbench-v2-manifest.json"
    material=parent/"longbench-v2-material.json"
    spec=read(lock)
    assert spec["protocol"]==READER and spec["inputs_sha256"]==digest(material)
    assert spec["orders"]==list(map(list,ORDERS)) and spec["cap"]==CAP
    old=read(material)
    codec,tok=load_locked_tokenizer(root)
    assert spec["tokenizer_sha256"]==digest(tok)
    marker=codec.encode("\n\n[Next selected passage]\n\n",add_special_tokens=False,verbose=False)
    original_marker=codec.encode("\n\n[... middle of source omitted ...]\n\n",add_special_tokens=False,verbose=False)
    with source.open() as stream:
        data=json.load(stream)
    assert len(data)==CASES==len(old["cases"])==len(spec["records"])
    contents,items,readout=[],[],[]
    begin=perf_counter()
    for i,(row,case,frozen) in enumerate(zip(data,old["cases"],spec["records"],strict=True)):
        assert row["_id"]==case["id"]==frozen["id"] and keyed(case)==frozen["digest"]
        assert sha256(row["context"].encode()).hexdigest()==frozen["source_sha256"]
        encoded=codec.encode(row["context"],add_special_tokens=False,verbose=False)
        assert len(encoded)==frozen["full_tokens"]
        chunks=[encoded[i:i+CHUNK] for i in range(0,len(encoded),CHUNK)]
        text=codec.batch_decode(chunks,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        order,has_match=order_chunks(row["question"],text)
        excerpt,spans=pick_chunks(chunks,order,marker,len(case["source_tokens"]))
        updated={"id":case["id"],"source_tokens":excerpt,"tails":case["tails"]}
        items.append(updated)
        kept=sum(b-a for a,b in spans)
        assert kept+len(marker)*(len(spans)-1)==len(excerpt)
        assert len(case["source_tokens"])+len(old["prefix"])+max(map(len,case["tails"]))==CAP
        previous=(len(case["source_tokens"])-len(original_marker))
        first=previous//2
        last=len(encoded)-(previous-first)
        overlap=sum(max(0,min(first,b)-a)+max(0,b-max(last,a)) for a,b in spans)
        readout.append({"id":case["id"],"available_chunks":len(chunks),"kept_source_tokens":kept,
                        "positions":spans,"matched_query_terms":has_match,
                        "overlap_with_head_tail_fraction":overlap/kept,"unchanged_width":len(excerpt)})
        contents.append({**frozen,"kept_tokens":kept,"digest":keyed(updated)})
        if (i+1)%100==0:
            print(i+1,"sources",round(perf_counter()-begin,2),"seconds",flush=True)
    payload=work/"longbench-v2-material.json"
    write_json(payload,{**old,"cases":items})
    write_json(work/"longbench-v2-manifest.json",
               {**spec,"parent_manifest_sha256":digest(lock),"inputs_sha256":digest(payload),
                "records":contents,"selection_protocol":PROTOCOL,"selection_source_sha256":digest(Path(__file__)),
                "selection_rows":readout,"chunk_width":CHUNK,"marker_size":len(marker),
                "prepare_wall_seconds":perf_counter()-begin})


def check_panel(folder,i):
    manifest=folder/"longbench-v2-manifest.json"
    pilot=folder/"longbench-v2-pilot.json"
    path=folder/f"longbench-v2-reader-{i}.json"
    result, gate=read(path),read(pilot)
    assert result["identity"]==gate["identity"] and result["pilot_sha256"]==digest(pilot)
    assert result["identity"]["manifest_sha256"]==digest(manifest) and gate["gate"]
    assert result["index"]==i
    return path,result


def summary(work,parent,output):
    lock=work/"longbench-v2-manifest.json"
    basis=parent/"longbench-v2-manifest.json"
    spec, prior=read(lock),read(basis)
    assert spec["selection_protocol"]==PROTOCOL and spec["parent_manifest_sha256"]==digest(basis)
    assert spec["selection_source_sha256"]==digest(Path(__file__))
    assert all(spec[key]==prior[key] for key in ("model","checkpoint_lock","orders","tokenizer_sha256","publisher_sha256"))
    cases=prior["records"]
    grouped=np.asarray([r["source_sha256"] for r in cases])
    labels=np.asarray([r["label"] for r in cases])
    for before,after in zip(cases,spec["records"],strict=True):
        allowed={"kept_tokens","digest"}
        assert {k:v for k,v in before.items() if k not in allowed}=={k:v for k,v in after.items() if k not in allowed}
    base, selected, question_drift=defaultdict(list),defaultdict(list),defaultdict(list)
    archived={lock.stem:digest(lock),"longbench-v2-pilot":digest(work/"longbench-v2-pilot.json")}
    comparison_parent={}
    for i,(seed,recipe,arm) in enumerate(RUNS):
        path, new=check_panel(work,i)
        old_path, old=check_panel(parent,i)
        assert new["identity"]["source_sha256"]==old["identity"]["source_sha256"]
        assert new["case_ids"]==old["case_ids"]==[r["id"] for r in cases]
        assert all(new[key]==old[key] for key in ("seed","recipe","arm","checkpoint_sha256"))
        a,b=(np.asarray(packet["scores"][MODES[1]]) for packet in (new,old))
        assert a.shape==b.shape==(CASES,4,4)
        change=float(np.max(np.abs(a-b)))
        a_pick,b_pick=(x.mean(axis=1).argmax(-1) for x in (a,b))
        agreement=float((a_pick==b_pick).mean())
        question_drift[arm].append({"max_logit_change":change,"decision_agreement":agreement})
        for packet,db in ((new,selected),(old,base)):
            matrix=np.asarray(packet["scores"][MODES[0]])
            assert matrix.shape==(CASES,4,4) and np.isfinite(matrix).all()
            db[arm].append(matrix)
        archived[path.stem]=digest(path)
        comparison_parent[old_path.stem]=digest(old_path)
    result={}
    valid=all(x["max_logit_change"]<=.15 and x["decision_agreement"]>=.995 for rows in question_drift.values() for x in rows)
    choices={}
    for arm in selected:
        before,after=map(np.stack,(base[arm],selected[arm]))
        b, b_acc=statistics(before,labels)
        a, a_acc=statistics(after,labels)
        choices[arm]=a_acc
        delta=document_ci(a_acc.astype(float)-b_acc,grouped)
        domains={}
        for key in sorted({r["domain"] for r in cases}):
            ids=np.array([r["domain"]==key for r in cases])
            domains[key]={"count":int(ids.sum()),"head_tail":float(b_acc[:,ids].mean()),
                          "bm25":float(a_acc[:,ids].mean())}
        result[arm]={"original":b,"localized":a,"paired":delta,"domains":domains,
                     "gate":valid and delta["mean"]>=.04 and delta["ci95_document"][0]>0}
    effect=document_ci(choices["kam"].astype(float)-choices["dot"],grouped)
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":archived,"parent_raw_sha256":comparison_parent,
                       "question_only_replay_pass":valid,"question_only_checks":dict(question_drift),
                       "median_overlap_with_head_tail":median(r["overlap_with_head_tail_fraction"] for r in spec["selection_rows"]),
                       "matched_query_terms":sum(r["matched_query_terms"] for r in spec["selection_rows"]),
                       "performance":result,"kam_minus_dot":effect})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    stages=p.add_subparsers(dest="phase",required=True)
    for mode,args in (("freeze",("work","parent","root")),("summary",("work","parent","output"))):
        c=stages.add_parser(mode)
        for name in args:c.add_argument(name,type=Path)
    a=p.parse_args()
    if a.phase=="freeze":freeze(a.work,a.parent,a.root)
    else:summary(a.work,a.parent,a.output)
