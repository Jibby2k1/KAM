#!/usr/bin/env python3
"""Tune a conditioned second-hop lexical rank on disjoint native MuSiQue inputs."""
import argparse
from collections import Counter
import itertools
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from kam_adapter_preservation import digest
from kam_lexical_ranking import rank
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_compact_retrieve_read import LIMIT, terms, weights
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, load_locked_tokenizer

PROTOCOL = "kam-native-anchor-conditioned-retrieval-v1"
FUSION = tuple(itertools.product((0.,.25,.5,1.),(0.,.015,.04)))
CONSTANT = 6.
MAX_CUES = 8


def title_link(title, text):
    title_words=terms(title)
    return len(title_words)>1 and f" {' '.join(title_words)} " in f" {' '.join(terms(text))} "


def context(row,shown,fit):
    documents=row["present"]
    counts=[Counter(terms(text)) for text in shown]
    query=set(terms(row["question"]))
    direct=[i-1 for i in rank(query,counts,*fit)["bm25"]]
    seed=direct[0]
    other=set().union(*(set(c) for i,c in enumerate(counts) if i!=seed))
    useful=(set(counts[seed]) & other)-query
    chosen=sorted(useful,key=lambda w:(-fit[0].get(w,0.),-counts[seed][w],w))[:MAX_CUES]
    extra=[i-1 for i in rank(set(chosen),counts,*fit)["bm25"]] if chosen else []
    r1={i:j for j,i in enumerate(direct,1)}
    r2={i:j for j,i in enumerate(extra,1)}
    graph={i:bool(title_link(doc["title"],shown[seed]) or title_link(documents[seed]["title"],shown[i]))
           for i,doc in enumerate(documents) if i!=seed}
    return seed,direct,r1,r2,graph


def select(detail, alpha, beta):
    seed,direct,r1,r2,graph=detail
    if not alpha and not beta:
        return direct[:LIMIT]
    candidates=sorted(direct[1:],key=lambda i:(
        -(1/(CONSTANT+r1[i])+ (alpha/(CONSTANT+r2[i]) if i in r2 else 0.) + beta*graph[i]),r1[i]))
    return [seed,*candidates[:LIMIT-1]]


def measures(row,chosen):
    docs=row["present"]
    supports=row["support_ids"]
    present={docs[i]["id"] for i in chosen}
    a=[key in present for key in supports]
    assert len(chosen)==LIMIT and len(set(chosen))==LIMIT
    return {"first":a[0],"second":a[1],"first_second":bool(a[0] and a[1]),
            "complete":all(a),"fraction":float(np.mean(a))}


def replay(root,work):
    fixture=work/"compact-retrieve-read"/"manifest.json"
    ready=read(fixture)
    source=work/"native-sufficiency-broad"
    origins={m:source/m/"manifest.json" for m in ("fit","test")}
    notes={m:read(path) for m,path in origins.items()}
    assert ready["training_manifest_sha256"]==digest(origins["fit"])
    assert notes["fit"]["archive_sha256"]==notes["test"]["archive_sha256"]
    for key in ("id","family"):
        assert {q[key] for q in notes["fit"]["cases"]}.isdisjoint(q[key] for q in notes["test"]["cases"])
    tok,lock=load_locked_tokenizer(root)
    assert all(note["tokenizer_sha256"]==ready["tokenizer_sha256"]==digest(lock) for note in notes.values())
    cap=notes["test"]["token_cap_per_native_passage"]
    assert cap==notes["fit"]["token_cap_per_native_passage"]

    def excerpt(d):
        tokens=tok.encode(display(d),add_special_tokens=False)
        return tok.decode(tokens[:cap])

    cache={}
    for mode,note in notes.items():
        raw=origins[mode].with_name("native-pairs.json")
        assert digest(raw)==note["raw_cases_sha256"]
        cache[mode]={q["id"]:q for q in read(raw)["cases"]}
    train_pool={d["id"]:d for row in cache["fit"].values() for field in ("present","missing") for d in row[field]}
    fit=weights([excerpt(d) for d in train_pool.values()])
    assert fit[2]==ready["idfs_from_training_native_documents"]
    tune=[]
    for ref in notes["fit"]["cases"]:
        row=cache["fit"][ref["id"]]
        detail=context(row,[excerpt(d) for d in row["present"]],fit)
        tune.append([measures(row,select(detail,*pair)) for pair in FUSION])
    training=[{"alpha":a,"beta":b,"complete":sum(row[i]["complete"] for row in tune),
               "first_second":sum(row[i]["first_second"] for row in tune)} for i,(a,b) in enumerate(FUSION)]
    selected=min(training,key=lambda cell:(-cell["complete"],-cell["first_second"],cell["alpha"],cell["beta"]))
    choice=(selected["alpha"],selected["beta"])
    cases=[]
    record_ms=[]
    for ref,frozen in zip(notes["test"]["cases"],ready["cases"],strict=True):
        row=cache["test"][ref["id"]]
        assert row["id"]==frozen["id"] and row["family"]==frozen["family"]
        shown=[excerpt(d) for d in row["present"]]
        start=perf_counter_ns()
        detail=context(row,shown,fit)
        blind=select(detail,0.,0.)
        after=select(detail,*choice)
        record_ms.append((perf_counter_ns()-start)/1e6)
        base,new=(measures(row,ids) for ids in (blind,after))
        expect=frozen["coverage"]["present"]["lexical"]
        assert (base["first"],base["complete"])==(expect["r1"],expect["all"])
        labels=set(row["support_ids"])
        anchor=row["present"][detail[0]]["id"]
        a,b=row["support_ids"][:2]
        linked=any(title_link(d["title"],text) for d in row["present"] if d["id"]==b
                   for source_doc,text in zip(row["present"],shown,strict=True) if source_doc["id"]==a)
        cases.append({k:ref[k] for k in ("id","family","depth")} |
                     {"native_forward_link":linked,"anchor_support":anchor in labels,"base":base,"conditioned":new})
    masks={"all":np.ones(len(cases),dtype=bool)}
    masks|={name:np.asarray([condition(r) for r in cases]) for name,condition in (
        ("two_hop",lambda r:r["depth"]==2),("three_hop",lambda r:r["depth"]==3),
        ("anchor_support",lambda r:r["anchor_support"]),("title_link",lambda r:r["native_forward_link"]),
        ("no_title_link",lambda r:not r["native_forward_link"]))}
    values={}
    for label,mask in masks.items():
        sample=[row for row,keep in zip(cases,mask,strict=True) if keep]
        names=np.asarray([r["family"] for r in sample])
        if not len(names):
            continue
        stats={}
        for metric in ("first","second","first_second","complete","fraction"):
            x,y=[np.asarray([r[a][metric] for r in sample],dtype=float) for a in ("base","conditioned")]
            stats[metric]={"baseline":float(x.mean()),"conditioned":float(y.mean()),
                           "interval":continuous_interval((y-x)[None,:],names)}
        values[label]={"count":len(sample),"metrics":stats}
    primary=values["all"]["metrics"]["complete"]["interval"]
    return {"protocol":PROTOCOL,"fixture_sha256":digest(fixture),
        "parent_sha256":{m:digest(p) for m,p in origins.items()},"train_pool_documents":fit[2],
        "train_cases":len(tune),"fitting_table":training,"selected":selected,
        "cases":cases,"paired":values,"scoring_ms_p50_p95":np.quantile(record_ms,[.5,.95]).tolist(),
        "primary_gate":primary["mean_delta"]>=.05 and primary["paired_family_bootstrap95_given_seeds"][0]>0.}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","work","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    write_json(a.output,replay(a.root,a.work))
