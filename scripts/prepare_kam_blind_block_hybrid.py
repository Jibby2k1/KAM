#!/usr/bin/env python3
"""Freeze blind BM25 block pins for the mirrored native answer selection inputs."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmark_kam_question_lexical_blocks import eligible,fit_weights,key_terms,rank
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_musique_route_transfer import PROTOCOL as PARENT,WIDTH
from prepare_kam_query_routing_fit import BLOCK
from probe_kam_question_route_frontier import collect_panels,terms

PROTOCOL="kam-blind-lexical-block-hybrid-v1"
PLACEMENTS=("early","far")
PINS=3


def visible_question(tokenizer,ids):
    head=tokenizer.decode(ids[:192],clean_up_tokenization_spaces=False)
    _,marker,q=head.partition("\n\nQuestion: ")
    assert marker
    q,marker,_=q.partition("\n\n")
    assert marker and terms(q)
    return terms(q)


def terminal_start(tokenizer,ids):
    marker=tokenizer.encode("\n\nPassage A:\n",add_special_tokens=False)
    starts=[i for i in range(len(ids)-1024,len(ids)-len(marker)) if ids[i:i+len(marker)]==marker]
    assert len(starts)==1
    return starts[0]


def prepare(root,work):
    source=work/"musique-route-transfer"
    manifest,inputs=source/"manifest.json",source/"inputs.json"
    spec,frames=map(read,(manifest,inputs))
    assert spec["protocol"]==PARENT and spec["inputs_sha256"]==digest(inputs) and spec["width"]==WIDTH
    cases=spec["questions"]
    assert len(cases)==64 and sum(r["linked"] for r in cases)==32
    tokenizer,lock=load_locked_tokenizer(root)
    _,fit_paths,panels=collect_panels(root,work)
    weights=fit_weights(tokenizer,panels["fit-4k"][1])
    first=frames["early"][::2]
    question={r["id"]:visible_question(tokenizer,r["ids"]) for r in first}
    wrong={}
    for linked in (False,True):
        group=[r["id"] for r in cases if r["linked"]==linked]
        for i,key in enumerate(group):
            alt=next(group[(i+j)%len(group)] for j in range(1,len(group))
                     if question[group[(i+j)%len(group)]]!=question[key])
            wrong[key]=question[alt]
    result={}
    for placement in PLACEMENTS:
        rows=frames[placement]
        out,times=[],[]
        for i,case in enumerate(cases):
            a,b=rows[2*i:2*i+2]
            assert (a["id"],b["id"],a["expected"],b["expected"])==(case["id"],case["id"],0,1)
            assert len(a["ids"])==len(b["ids"])==WIDTH
            start=perf_counter_ns()
            ids=a["ids"]
            q=visible_question(tokenizer,ids)
            stop=terminal_start(tokenizer,ids)
            assert stop==terminal_start(tokenizer,b["ids"]) and ids[:stop]==b["ids"][:stop]
            assert q==question[case["id"]]
            keys=key_terms(tokenizer,ids)
            bound=stop//BLOCK
            choices=range(1,min(bound,eligible(WIDTH).stop))
            assert len(choices)>=PINS
            keys=keys[:len(choices)]
            blind=rank(q,keys,*weights)["bm25"]
            times.append((perf_counter_ns()-start)/1e6)
            other=rank(wrong[case["id"]],keys,*weights)["bm25"]
            gold=case["bridge_blocks"][placement]
            assert set(gold)<=set(choices)
            oracle=[i for i in blind if i in gold]+[i for i in other if i not in gold]
            out.append({"id":case["id"],"family":case["family"],"linked":case["linked"],"gold_blocks":gold,
                        "blind":blind[:PINS],"other_question":other[:PINS],"annotated":oracle[:PINS]})
        hit=lambda mode:sum(bool(set(r[mode])&set(r["gold_blocks"])) for r in out)/len(out)
        result[placement]={"cases":out,"blind_hit":hit("blind"),"other_question_hit":hit("other_question"),
                           "cpu_scan_ms":np.quantile(times,[.5,.95]).tolist()}
    far=result["far"]
    write_json(work/"blind-block-hybrid-plan.json",{"protocol":PROTOCOL,"width":WIDTH,"n_pins":PINS,
        "source_sha256":digest(manifest),"tokenizer_sha256":digest(lock),"idf_training_sha256":digest(fit_paths[0]),
        "placements":result,"cpu_gate":far["blind_hit"]>=.35 and far["blind_hit"]-far["other_question_hit"]>=.20})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","work"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    prepare(a.root,a.work)
