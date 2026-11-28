#!/usr/bin/env python3
"""Replicate a locked 8K allocation on a disjoint official HotpotQA shard."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from audit_kam_natural_data import stable
from benchmark_kam_sparse_live_read import profile
from eval_kam_backbone_shortlist import load
from eval_kam_long_sparse import retrieval_score
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_layer_budget import ScheduledAttention
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import audit, write_json
from prepare_kam_long_hotpot_transfer import candidate, dataset, documents
from prepare_kam_long_sparse import load_locked_tokenizer, tokenize_retrieval
from prepare_kam_natural_router import title_key

PROTOCOL = "kam-hotpot-8k-replication-v1"
SOURCE_SHA = "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f"
PER_COHORT = 128
WIDTH = 8192
ARMS = ("flash","protected","alternating","output-selected")
RUNS = tuple((seed,arm) for seed in SEEDS for arm in ARMS)
TITLES = ("earlier","gold","foil")


def read(path):
    return json.loads(path.read_text())


def prepare(root,work):
    source=work/"source.parquet"
    assert digest(source)==SOURCE_SHA
    earlier_path=work/"prior-questions.json"
    earlier=read(earlier_path)
    prior_titles={title_key(row[side]["title"]) for row in earlier["cases"] for side in TITLES}
    prior_ids={row["id"] for row in earlier["cases"]}
    reserved_path=work/"prior-reservations.txt"
    excluded=set(reserved_path.read_text().split()) | prior_ids
    used=set(prior_titles)

    cases,banks,counts=[],{},Counter()
    for row in sorted(dataset(source),key=lambda r:stable(PROTOCOL+r["_id"])):
        docs=documents(row)
        supported={n for n,_ in row["supporting_facts"]}
        for name,p in docs.items():
            if name not in supported and title_key(name) not in prior_titles:
                banks[p["id"]]=p
        if row["_id"] in excluded:
            continue
        selected=candidate(row,docs,"train")
        if selected is None:
            continue
        cohort=selected["anchored_foil"]
        titles={title_key(selected[k]["title"]) for k in TITLES}
        if len(titles)!=3 or titles & used or counts[cohort]>=PER_COHORT+48:
            continue
        used |= titles
        counts[cohort]+=1
        selected["distractors"]=[p for p in selected["distractors"] if title_key(p["title"]) not in prior_titles]
        cases.append(selected)
    assert all(counts[k]>=PER_COHORT for k in (True,False)),counts
    bank=[banks[k] for k in sorted(banks,key=lambda k:stable(PROTOCOL+k))[:3000]]
    tokenizer,tokenizer_path=load_locked_tokenizer(root)
    inputs, test=[],[]
    for linked in (True,False):
        matched=[r for r in cases if r["anchored_foil"]==linked]
        a,b=tokenize_retrieval(tokenizer,{"cases":matched,"filler_bank":bank},PER_COHORT,context=WIDTH)
        inputs.extend(a)
        test.extend(b)
    chosen={r["id"] for r in test}
    assert len(chosen)==2*PER_COHORT and excluded.isdisjoint(chosen)
    assert all(title_key(r[k]["title"]) not in prior_titles for r in cases if r["id"] in chosen for k in TITLES)
    provenance=work/"replication-inputs.json"
    write_json(provenance,inputs)
    audited={p["id"]:p["body"] for r in cases if r["id"] in chosen for p in (r[k] for k in TITLES)}
    audit_dir=work/"audit"
    audit_dir.mkdir(exist_ok=True)
    write_json(audit_dir/"dev.json",[])
    write_json(audit_dir/"test.json",[{"id":k,"problem":v} for k,v in sorted(audited.items())])
    audit_path=work/"replication-source-audit.json"
    audit(root,audit_dir,audit_path)
    write_json(work/"replication-manifest.json",{"protocol":PROTOCOL,"source_sha256":SOURCE_SHA,
        "held_publisher_split":"train second shard","prior_questions_sha256":digest(earlier_path),
        "reservations_sha256":digest(reserved_path),"prior_title_count":len(prior_titles),"reserved_ids":len(excluded),
        "tokenizer_sha256":digest(tokenizer_path),"input_sha256":digest(provenance),
        "source_audit_sha256":digest(audit_path),"width":WIDTH,"questions":test})


@torch.inference_mode()
def run(root,source,work,mode,index):
    seed,arm=RUNS[index] if mode=="evaluate" else (SEEDS[0],"profile")
    fixture_path=work/"replication-manifest.json"
    spec=read(fixture_path)
    input_path=work/"replication-inputs.json"
    assert (spec["protocol"],spec["source_sha256"],spec["input_sha256"])==(PROTOCOL,SOURCE_SHA,digest(input_path))
    sel=work/"layer-budget-selection.json"
    setup=read(sel)
    model,stack,projection,_,checkpoint,attention=load(root,source,work,seed,ScheduledAttention)
    assert setup["protocol"]=="kam-layer-budget-v1" and setup["checkpoints"][str(seed)]==checkpoint
    attention.schedule=setup["schedule"]
    data=read(input_path)
    with attention.installed():
        if mode=="evaluate":
            attention.mode=arm
            result=retrieval_score(model,stack,projection,{"retrieval":data},context=WIDTH)
        else:
            token=torch.tensor([data[0]["ids"]],device="cuda")
            mask=torch.ones_like(token,dtype=torch.bool)
            def action(m):
                attention.mode=m
                return next_logits(model,stack,token,mask,projection=projection)[0]
            result=profile({m:lambda m=m:action(m) for m in ARMS},repeats=15)
    label=f"replication-{seed}-{arm}.json" if mode=="evaluate" else "replication-profile.json"
    write_json(work/label,{"protocol":PROTOCOL,"gpu":GPU,"seed":seed,"arm":arm,"manifest_sha256":digest(fixture_path),
        "checkpoint_sha256":checkpoint,"selection_sha256":digest(sel),"result":result})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","work"):
        cli.add_argument(k,type=Path)
    cli.add_argument("mode",choices=("prepare","evaluate","benchmark"))
    cli.add_argument("index",type=int,nargs="?",choices=range(len(RUNS)))
    a=cli.parse_args()
    if a.mode=="prepare":
        prepare(a.root,a.work)
    else:
        run(a.root,a.source,a.work,a.mode,a.index)
