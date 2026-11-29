#!/usr/bin/env python3
"""Train lexical sufficiency controls on the exact native fit/test passages."""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np

from audit_kam_natural_data import words
from benchmark_kam_endpoint_lexical import fit
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES, PASSAGE_TOKENS
from kam_paired_evidence_metrics import answerability, continuous_interval

PROTOCOL = "kam-native-sufficiency-lexical-v1"
STOP = set("the a an in of and or for on with by as at is are was were what when where who which how did does it to from"
           " be been that this these those first second of s".split())


def terms(text):
    return [w for w in words(text) if w not in STOP and len(w)>1]


def documents(tokenizer, path):
    manifest = path/"manifest.json"
    source = path/"native-pairs.json"
    frozen = read(manifest)
    assert frozen["raw_cases_sha256"]==digest(source) and frozen["token_cap_per_native_passage"]==PASSAGE_TOKENS
    original = {r["id"]:r for r in read(source)["cases"]}
    samples = []
    for row in frozen["cases"]:
        raw = original[row["id"]]
        assert raw["family"]==row["family"] and raw["depth"]==row["depth"]
        pairs = []
        for label in CLASSES:
            docs = raw[label]
            assert [d["id"] for d in docs]==row["native_document_ids"][label]
            visible = []
            for doc in docs:
                token_ids = tokenizer.encode(display(doc), add_special_tokens=False,truncation=True,
                                             max_length=PASSAGE_TOKENS)
                text = tokenizer.decode(token_ids)
                title = words(doc["title"])
                body = words(text)
                assert body
                if title!=body[:len(title)]:
                    title = words(text.split(". ",1)[0])
                visible.append((doc["id"], terms(text), tuple(title), text))
            pairs.append(visible)
        samples.append((row,terms(raw["question"]),pairs))
    return samples,digest(manifest)


def idf(samples):
    vocabulary={}
    for _,_,pair in samples:
        for docs in pair:
            for name,tokens,_,_ in docs:
                vocabulary.setdefault(name,set(tokens))
    n = len(vocabulary)
    df = Counter(word for tokens in vocabulary.values() for word in tokens)
    return {w: math.log1p((n-k+.5)/(k+.5)) for w,k in df.items()}, n


def summarize_sorted(xs):
    a=np.asarray(xs,dtype=float)
    return (float(a.mean()),float(a.std()),float(np.max(a)),float(np.min(a)))


def features(query, docs, vocabulary, n):
    contexts=[x[1] for x in docs]
    keys=[set(x) for x in contexts]
    length=[len(x) for x in contexts]
    styles=summarize_sorted(length)+summarize_sorted([len(k)/max(1,l) for k,l in zip(keys,length,strict=True)])
    styles+=summarize_sorted([sum(c.isdigit() for c in d[3])/len(d[3]) for d in docs])
    q=set(query)
    mean_length=max(1,float(np.mean(length)))
    frequency=[Counter(t) for t in contexts]
    weights={w:vocabulary.get(w,math.log1p((n+.5)/.5)) for w in q}
    full=sum(weights.values()) or 1.
    relevance=[sum(value * (2.2*f[w] / (f[w]+1.2*(.25+.75*l/mean_length)))
                   for w,value in weights.items() if f[w])/full for f,l in zip(frequency,length,strict=True)]
    highest=sorted(range(len(docs)),key=lambda j:(-relevance[j],j))
    coverage=[len(set.union(*(keys[i] for i in highest[:k]))&q)/max(1,len(q)) for k in (1,2,4,20)]
    match=summarize_sorted(relevance)+tuple(relevance[i] for i in highest[:4])+tuple(coverage)
    title_pairs=[(index, title) for index,(_,_,title,_) in enumerate(docs) if len(title)>=2]
    bodies=[tuple(words(x[3])) for x in docs]
    edges=[[(j,len(set(title)&q)) for j,title in title_pairs if i!=j and any(
        body[k:k+len(title)]==title for k in range(len(body)-len(title)+1))] for i,body in enumerate(bodies)]
    connected=summarize_sorted([len(v) for v in edges])
    connected+=tuple(sum(len(edges[i]) for i in highest[:k]) for k in (1,2,4))
    reach=max((relevance[i]+relevance[j] for i,row in enumerate(edges) for j,_ in row),default=0.)
    connected += (reach, max((count for row in edges for _,count in row),default=0))
    return np.array(styles+match+connected)


def arrays(samples,vocabulary,n):
    return np.stack([[features(q,docs,vocabulary,n) for docs in pair] for _,q,pair in samples])


def evaluate(root, work):
    tokenizer,tok=load_locked_tokenizer(root)
    base=work/"native-sufficiency-broad"
    train, fit_hash=documents(tokenizer,base/"fit")
    test, test_hash=documents(tokenizer,base/"test")
    audit=read(base/"input-audit.json")
    assert audit["passed"] and (audit["fit_manifest_sha256"],audit["test_manifest_sha256"])==(fit_hash,test_hash)
    for key in ("id","family"):
        assert {r[key] for r,_,_ in train}.isdisjoint({r[key] for r,_,_ in test})
    vocab, doc_count=idf(train)
    a,b=arrays(train,vocab,doc_count), arrays(test,vocab,doc_count)
    assert a.shape==(128,2,33) and b.shape==(116,2,33)
    fit_choice=np.array([1.,-1.])
    family=np.asarray([row["family"] for row,_,_ in test])
    terminal=np.asarray([row["terminal_missing"] for row,_,_ in test])
    outcomes={}
    for experiment, columns in (("structure",12),("question_match",24),("title_links",33)):
        x=np.concatenate((a[:,:,:columns],np.ones((len(a),2,1))),axis=-1)
        beta=fit((x*fit_choice[None,:,None]).reshape(-1,columns+1))
        score=b[:,:,:columns]@beta[:-1]+beta[-1]
        signed=score[None,:,:]*fit_choice[None,None,:]
        spans={"all":np.ones_like(terminal),"earlier_missing":~terminal,"terminal_missing":terminal}
        report={}
        for group, keep in spans.items():
            values=signed[:,keep]
            paired=values.sum(axis=-1)
            rank=(paired>0)+.5*(paired==0)
            report[group]=answerability(values) | {"rank_vs_half":continuous_interval(rank-.5,family[keep]),
                "count":int(keep.sum())}
        outcomes[experiment]={"scores":score.tolist(),"metrics":report,"weights":beta.tolist()}
    write_json(work/"native-sufficiency-lexical.json", {"protocol":PROTOCOL,"fit_sha256":fit_hash,
        "test_sha256":test_hash,"tokenizer_sha256":digest(tok),"training_documents":doc_count,
        "test_ids":[row["id"] for row,_,_ in test],"outcomes":outcomes})


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for key in ("root","work"):
        a.add_argument(key,type=Path)
    args=a.parse_args()
    evaluate(args.root,args.work)
