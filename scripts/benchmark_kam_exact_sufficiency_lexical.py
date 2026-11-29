#!/usr/bin/env python3
"""Score exact-deletion cases with question matching and shape alone."""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np

from benchmark_kam_endpoint_lexical import fit
from benchmark_kam_native_sufficiency_lexical import terms
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import answerability, continuous_interval
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES

PROTOCOL = "kam-exact-delete-sufficiency-lexical-v1"


def decode_sections(tokenizer, row):
    text=tokenizer.decode(row["ids"])
    _, marker, body=text.partition("\n\nQuestion: ")
    assert marker
    question=body.split("\n\n",1)[0]
    _, marker, candidate=body.rpartition("Candidate passages:\n\n")
    assert marker and question
    before, marker, _=candidate.rpartition("\n\nA.")
    assert marker
    return question,before.split("Additional reference passages:\n",1)[0].strip()


def load(tokenizer, directory, layout):
    path=directory/"manifest.json"
    spec=read(path)
    f=directory/f"answerability-{layout}.json"
    assert spec["input_sha256"][layout]==digest(f)
    prompt=read(f)
    cases=spec["cases"]
    expected=[(r["id"]+"@"+c,r["family"],o) for r in cases for c in CLASSES for o in (0,1)]
    assert [(r["id"],r["family"],r["expected"]) for r in prompt]==expected
    result=[]
    for start in range(0,len(prompt),4):
        a,b,c,d=(decode_sections(tokenizer,row) for row in prompt[start:start+4])
        assert a==b and c==d and a[0]==c[0] and a[1]!=c[1]
        result.append((a[0],a[1],c[1]))
    return cases,result,digest(path)


def question_stats(q, passage, idf):
    items, question=terms(passage),terms(q)
    v, seen=set(items),set(question)
    frequency=Counter(items)
    weight={w:idf.get(w,1.) for w in seen}
    denom = max(1e-12,sum(weight.values()))
    bigrams=set(zip(items,items[1:]))
    q_big=set(zip(question,question[1:]))
    body=len(passage)
    return np.array((math.log1p(len(items)),len(v)/max(1,len(items)),sum(c.isdigit() for c in passage)/body,
                     sum(c.isupper() for c in passage)/body,len(v&seen)/max(1,len(seen)),
                     len(v&seen)/max(1,len(v|seen)),len(bigrams&q_big)/max(1,len(q_big)),
                     sum(weight[w]*frequency[w]/(1+frequency[w]) for w in seen)/denom))


def measure(root,work):
    tokenizer,tok=load_locked_tokenizer(root)
    train=work/"paired-sufficiency-fit"
    test=work/"musique-oracle-answerability"
    train_cases,a,f=load(tokenizer,train,"8192-late")
    frozen,b,t=load(tokenizer,test,"late")
    assert a==load(tokenizer,train,"4096-early")[1]
    assert b==load(tokenizer,test,"compact")[1] and b==load(tokenizer,test,"early")[1]
    assert len(a)==54 and len(b)==60
    for key in ("id","family"):
        assert {r[key] for r in train_cases}.isdisjoint(r[key] for r in frozen)
    n=2*len(a)
    vocab=Counter(word for _,plus,minus in a for passage in (plus,minus) for word in set(terms(passage)))
    idf={word:math.log1p((n-count+.5)/(count+.5)) for word,count in vocab.items()}
    split = [np.asarray([[question_stats(q,text,idf) for text in (good,bad)] for q,good,bad in x]) for x in (a,b)]
    fit_rows,test_rows=split
    label=np.array([1.,-1.])
    family=np.asarray([r["family"] for r in frozen])
    sets={"all":np.ones(len(frozen),dtype=bool),
          "no_duplicate_witness":np.asarray([not r["same_witness_elsewhere"] for r in frozen])}
    outcomes={}
    for name,dims in (("structure",4),("lexical_match",8)):
        design=np.concatenate((fit_rows[:,:,:dims],np.ones((len(a),2,1))),axis=-1)
        coef=fit((design*label[None,:,None]).reshape(-1,dims+1))
        scores=test_rows[:,:,:dims]@coef[:-1]+coef[-1]
        signed=(scores*label)[None,:,:]
        statistics={}
        for key,keep in sets.items():
            val=signed[:,keep]
            gap=val.sum(axis=-1)
            ranks=(gap>0)+.5*(gap==0)
            statistics[key]=answerability(val) | {"rank_vs_chance":continuous_interval(ranks-.5,family[keep])}
        outcomes[name]={"scores":scores.tolist(),"weights":coef.tolist(),"outcomes":statistics}
    write_json(work/"exact-sufficiency-lexical.json",{"protocol":PROTOCOL,"train_sha256":f,
        "test_sha256":t,"tokenizer_sha256":digest(tok),"test_ids":[r["id"] for r in frozen],"outcomes":outcomes})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    measure(a.root,a.work)
