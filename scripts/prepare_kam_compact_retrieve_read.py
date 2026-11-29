#!/usr/bin/env python3
"""Freeze equal-budget lexical and annotated compact readers on native MuSiQue."""
import argparse
from collections import Counter
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from audit_kam_natural_data import words
from kam_lexical_ranking import rank
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_candidate_free_deletion import DECODE_CAP, MARKER
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, literal, load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES, question_key

PROTOCOL = "kam-native-compact-retrieve-read-v1"
WIDTH, LIMIT = 1024, 4
MODES = ("first_four","lexical","annotated")
CHUNKS = ((0,116),(116,232))


def terms(text):
    return [w for w in words(text) if len(w)>2]


def weights(documents):
    cells=[Counter(terms(text)) for text in documents]
    assert cells and all(cells)
    n=len(cells)
    freqs=Counter(w for row in cells for w in row)
    idf={w:math.log1p((n-f+.5)/(f+.5)) for w,f in freqs.items()}
    return idf,float(np.mean([sum(row.values()) for row in cells])),n


def select(row,displayed,status,fit):
    native=row[status]
    assert len(native)==len(displayed)==20
    vocabulary=set(terms(row["question"]))
    documents=[Counter(terms(text)) for text in displayed]
    lexical=[i-1 for i in rank(vocabulary,documents,*fit)["bm25"]]
    lexical_top=set(lexical[:LIMIT])
    remaining=set(row["support_ids"])
    oracle=[]
    # Choose at most one native occurrence per source support ID.
    for i in lexical:
        key=native[i]["id"]
        if key in remaining:
            oracle.append(i)
            remaining.remove(key)
    assert len(oracle)<=LIMIT
    used=set(oracle)
    oracle.extend(i for i in lexical if i not in used)
    selected={"first_four":set(range(LIMIT)),"lexical":lexical_top,"annotated":set(oracle[:LIMIT])}
    assert all(len(x)==LIMIT for x in selected.values())
    return {mode:sorted(selected[mode]) for mode in MODES}


def prepare(root,work,gold,*,selector=select, modes=MODES, directory="compact-retrieve-read",
            protocol=PROTOCOL, extra=None, encode_candidates=None, width=WIDTH, preserve_suffix_from=None):
    base=work/"native-sufficiency-broad"
    train,heldout=base/"fit",base/"test"
    fit_path,eval_path,raw_path=train/"manifest.json",heldout/"manifest.json",heldout/"native-pairs.json"
    fit,ref,target=map(read,(fit_path,eval_path,gold))
    spec=work/"native-generation"/"manifest.json"
    exact_native=read(spec)
    assert exact_native["native_manifest_sha256"]==target["publisher_manifest_sha256"]==digest(eval_path)
    assert exact_native["target_sha256"]==digest(gold) and ref["raw_cases_sha256"]==digest(raw_path)
    assert fit["raw_cases_sha256"]==digest(train/"native-pairs.json")
    assert fit["design"]=="fit" and ref["design"]=="test"
    # Use the stricter previous document-key and relation-family exclusions.
    gate=read(base/"input-audit.json")
    assert gate["passed"] and gate["fit_manifest_sha256"]==digest(fit_path) and gate["test_manifest_sha256"]==digest(eval_path)
    for key in ("id","family"):
        assert {r[key] for r in fit["cases"]}.isdisjoint(r[key] for r in ref["cases"])
    tokenizer,lock=load_locked_tokenizer(root)
    assert fit["tokenizer_sha256"]==ref["tokenizer_sha256"]==digest(lock)
    cap=ref["token_cap_per_native_passage"]
    assert cap==fit["token_cap_per_native_passage"]

    def encode(text):
        return tokenizer.encode(text,add_special_tokens=False)

    if encode_candidates is None:
        def encode_candidates(encode, passages):
            return encode("Candidate passages:\n\n" + "\n\n".join(passages))

    reference_heading=encode("Additional reference passages:\n\n")

    def excerpt(doc):
        return tokenizer.decode(encode(display(doc))[:cap])

    fit_pool={d["id"]:d for row in read(train/"native-pairs.json")["cases"] for status in CLASSES for d in row[status]}
    fit_weights=weights([excerpt(d) for d in fit_pool.values()])
    source={r["id"]:r for r in read(raw_path)["cases"]}
    rows=[source[r["id"]] for r in ref["cases"]]
    supports={doc_id for row in rows for doc_id in row["support_ids"]}
    pool={doc["id"]:doc for row in rows for status in CLASSES for doc in row[status] if doc["id"] not in supports}
    cases,score_ms=[],[]
    prefix_lengths=set()
    outputs={mode:[] for mode in modes}
    for row,meta in zip(rows,ref["cases"],strict=True):
        assert (row["id"],row["family"],row["depth"])==(meta["id"],meta["family"],meta["depth"])
        answer=target["answers"][row["id"]]
        assert answer["question_sha256"]==question_key(row["question"])
        assert set(answer["answers"])<=set(row["support_checks"][-1]["literals"])
        user=("Use only the Candidate passages to answer the question. Earlier reference passages can be ignored. "
              "Return the shortest exact answer with no explanation. If a required link is missing, write INSUFFICIENT.\n\n"
              +MARKER+"\n\nQuestion: "+row["question"])
        text=tokenizer.apply_chat_template([{"role":"user","content":user}],tokenize=False,add_generation_prompt=True)
        prefix,suffix=map(encode,text.split(MARKER))
        prefix_lengths.add(len(prefix)+len(reference_heading))
        fill=reference_heading.copy()
        for doc_id in meta["supplemental_ids"]:
            text=display(pool[doc_id])
            assert not any(literal(term,text) for term in row["fill_terms"])
            fill+=encode(text+"\n\n")[:192]
            if len(fill)>=width:
                break
        assert len(fill)>=width
        coverage={}
        wanted=set(row["support_ids"])
        for status in CLASSES:
            docs=row[status]
            assert [doc["id"] for doc in docs]==meta["native_document_ids"][status]
            shown=[excerpt(d) for d in docs]
            stamp=perf_counter_ns()
            choices=selector(row,shown,status,fit_weights)
            assert set(choices)==set(modes)
            score_ms.append((perf_counter_ns()-stamp)/1e6)
            available=wanted & {d["id"] for d in docs}
            assert (available==wanted)==(status=="present")
            coverage[status]={}
            for mode,ids in choices.items():
                assert len(ids)==LIMIT and len(set(ids))==LIMIT
                selected=wanted & {docs[i]["id"] for i in ids}
                if mode=="annotated":
                    assert selected==available
                coverage[status][mode]={"r1":row["support_ids"][0] in selected,"all":selected==wanted,
                                             "available":len(available),"retained":len(selected)}
                body=encode_candidates(encode,[shown[i] for i in ids])
                filler=width-DECODE_CAP-len(prefix)-len(suffix)-len(body)
                assert filler>len(reference_heading)
                references=fill[:filler]
                if preserve_suffix_from is not None:
                    original=filler-(width-preserve_suffix_from)
                    heading=len(reference_heading)
                    assert heading<original<filler
                    references=fill[:heading]+fill[original:filler]+fill[heading:original]
                ids_full=prefix+references+body+suffix
                assert len(ids_full)==width-DECODE_CAP
                outputs[mode].append({"id":row["id"],"status":status,"ids":ids_full,"answers":answer["answers"]})
        cases.append({k:meta[k] for k in ("id","family","depth","terminal_missing")} | {"coverage":coverage})
    assert len(cases)==116 and all(len(rows)==232 for rows in outputs.values())
    out=work/directory
    out.mkdir(exist_ok=True)
    hashes={}
    for mode,rows in outputs.items():
        path=out/f"tokens-{mode}.json"
        write_json(path,rows)
        hashes[mode]=digest(path)
    suffix_audit={}
    if preserve_suffix_from is not None:
        assert len(prefix_lengths)==1
        suffix_audit={"fixed_prefix_tokens":prefix_lengths.pop(),"preserve_suffix_from":preserve_suffix_from}
    write_json(out/"manifest.json",{"protocol":protocol,"width":width,"decode_cap":DECODE_CAP,
        "chunks":CHUNKS,"candidate_limit":LIMIT,"idfs_from_training_native_documents":fit_weights[2],
        "cpu_selection_ms_p50_p95":np.quantile(score_ms,[.5,.95]).tolist(),"training_manifest_sha256":digest(fit_path),
        "original_native_fixture_sha256":digest(spec),"tokenizer_sha256":digest(lock),
        "input_sha256":hashes,"cases":cases} | suffix_audit | (extra or {}))
    print(f"Verified equal four-passage selection and coverage labels across {len(cases)} native pairs.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","work","gold"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    prepare(a.root,a.work,a.gold)
