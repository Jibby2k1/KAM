"""Attach a causally available second token to each original cache record."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from capture import AUTHORS as CROSS_BOOKS, parse as old_parse
from prepare import SOURCES as FIRST_BOOKS, TARGETS, TOKENIZER, book, norm, sha, tape, tokenize, write

BOOKS={
    "wilde":("174",20,"38f36b510417177aa87a6a24c968e3ec63a447b7df36a9c1a7c5a3f2d9e51547"),
    "stoker":("345",27,"96cd16eacdbfebae8fdda5591f66e0cc8ee76be18e0cd1aca02bc00615782d28"),
    "dana":("4277",36,"d32ba8c9616b2803c43f27b3096e96049dc83f16c8037f3352ad70e0a433d662"),
}


def load(path):
    with np.load(path) as a:
        return dict(a)


def body(path,name,kind):
    code,n,digest=kind
    if sha(path)!=digest:
        raise ValueError(f"wrong {name} book revision")
    s=path.read_text(encoding="utf-8-sig").split("*** START OF THE PROJECT GUTENBERG EBOOK",1)[1]
    s=s.split("*** END OF THE PROJECT GUTENBERG EBOOK",1)[0]
    end=r"(?m)^TWENTY-FOUR YEARS AFTER[ \t]*$" if name=="dana" else r"(?m)^[ \t]*THE END[ \t]*$"
    s=re.split(end,s,maxsplit=1)[0]
    chapters=list(re.finditer(r"^CHAPTER ([IVXLCDM]+)\.?[ \t]*$",s,re.M))
    if len(chapters)!=n or len({m[1] for m in chapters})!=n:
        raise ValueError(f"expected {n} distinct numbered chapters in {name}, found {len(chapters)}")
    result={}
    for index,m in enumerate(chapters):
        stop=chapters[index+1].start() if index+1<len(chapters) else len(s)
        result[f"{name}:{index+1:02d}"]=[" ".join(p.split()) for p in re.split(r"\n\s*\n",s[m.end():stop]) if p.strip()]
    return result


def windows_in(chapter,tok,name):
    tokens=tokenize(tok,chapter)
    starts=np.arange(0,len(tokens)-128,64)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"big"))
    if len(starts)>12:
        starts=np.sort(rng.choice(starts,12,replace=False))
    rows=tokens[starts[:,None]+np.arange(129)]
    index={}
    for row,begin in zip(rows,starts):
        index.setdefault(row.tobytes(),begin)
    return tokens,index


def attach(data,chapters,tok):
    second=np.zeros_like(data["value"])
    keys_checked=0
    anchors_checked=0
    min_margin=2048
    for name,txt in chapters.items():
        ids=np.flatnonzero(data["groups"]==name)
        if not len(ids):
            raise ValueError(f"no retained windows in {name}")
        tokens,index=windows_in(txt,tok,name)
        origins=np.array([index[data["windows"][i].tobytes()] for i in ids])
        sites=origins[:,None]+np.arange(65,129)
        np.testing.assert_array_equal(tokens[sites],data["windows"][ids,65:])
        phase=(ids[:,None]*TARGETS+np.arange(TARGETS)).ravel()
        ages=data["age"][phase]
        p=data["depth"][phase]>0
        ix=sites.reshape(-1,1)-ages
        time=np.broadcast_to(sites.reshape(-1,1),ix.shape)
        if np.any(ix[p]<1) or np.any(ix[p]+1>=time[p]):
            raise ValueError("a stored successor occurs at or after the query")
        np.testing.assert_array_equal(tokens[ix[p]],data["value"][phase][p])
        second[phase]=np.where(p,tokens[ix+1],0)
        keys_checked+=int(p.sum())
        anchors_checked+=len(phase)
        min_margin=min(min_margin,int((time[p]-ix[p]-1).min()))
    return second,{"verified_records":keys_checked,"verified_base_targets":anchors_checked,
                   "minimum_successor_lead":min_margin}


def build(root,previous,cross,old,new,gutenberg):
    tok_path=previous/"model"/"tokenizer.json"
    if sha(tok_path)!=TOKENIZER:
        raise ValueError("tokenizer revision changed")
    tok=Tokenizer.from_file(str(tok_path))
    previous_receipt=json.loads((previous/"source-receipt.json").read_text())
    cross_receipt=json.loads((cross/"source-receipt.json").read_text())
    count_path=previous/"count-train.npz"
    if sha(count_path)!=previous_receipt["count_sha256"]:
        raise ValueError("count reference corpus changed")
    c=load(count_path)
    seen=set()
    for folder,receipt in ((previous,previous_receipt),(cross,cross_receipt)):
        for name,record in receipt["sources"].items():
            path=folder/f"{name}.npz"
            if sha(path)!=record["sha256"]:
                raise ValueError("prior source changed")
            seen.update(hashlib.sha256(row.tobytes()).hexdigest() for row in load(path)["windows"])
    for ids in np.split(c["ids"],c["ends"][:-1]):
        seen.update(hashlib.sha256(ids[i:i+129].tobytes()).hexdigest() for i in range(len(ids)-128))
    prepared=json.loads((old/"documents.json").read_text())
    addition=json.loads((new/"documents.json").read_text())
    prior_para={norm(p) for roles in (prepared,addition) for d in roles.values() for text in d.values() for p in text.splitlines()}
    for label,(number,n,pat,digest) in FIRST_BOOKS.items():
        prior_para.update(norm(p) for _,seq in book(previous/"raw"/f"{number}.txt",label,n,pat,digest) for p in seq)
    for label,(number,digest) in CROSS_BOOKS.items():
        prior_para.update(norm(p) for seq in old_parse(cross/"raw"/f"{number}.txt",label,digest).values() for p in seq)
    for number in ("1342","2701","23"):
        prior_para.update(norm(s) for s in re.split(r"\n\s*\n",(gutenberg/f"{number}.txt").read_text(encoding="utf-8-sig")) if s.strip())
    choices={name:body(root/"raw"/f"{spec[0]}.txt",name,spec) for name,spec in BOOKS.items()}
    all_para=Counter(norm(x) for book_ in choices.values() for chapter in book_.values() for x in chapter)

    dev=load(previous/"dev.npz")
    second,checks=attach(dev,{**prepared["test_government"],**prepared["test_history"]},tok)
    dev_path=root/"dev-second.npz"
    np.savez_compressed(dev_path,second=second)
    output={"tokenizer_sha256":TOKENIZER,
            "dev":{"base_sha256":sha(previous/"dev.npz"),"successor_sha256":sha(dev_path),**checks},"sources":{}}
    for name,chapters in choices.items():
        kept={k:[s for s in p if norm(s) not in prior_para and all_para[norm(s)]==1] for k,p in chapters.items()}
        joined={k:"\n".join(v) for k,v in kept.items()}
        native,checks,overlap=tape(joined,tok,c["delimiters"],seen,12)
        path=root/f"{name}.npz"
        np.savez_compressed(path,**native)
        second,restored=attach(native,joined,tok)
        backed=root/f"{name}-second.npz"
        np.savez_compressed(backed,second=second)
        code,n,digest=BOOKS[name]
        output["sources"][name]={"sha256":sha(path),"successor_sha256":sha(backed),"source_sha256":digest,
                                  "source_url":f"https://www.gutenberg.org/ebooks/{code}","chapters":n,
                                  "targets":len(native["windows"])*TARGETS,"exact_overlap_exclusions":overlap,
                                  "future_brute_fixtures":checks,"excluded_paragraphs":sum(len(v)-len(kept[k]) for k,v in chapters.items()),
                                  **restored}
    write(root/"source-receipt.json",output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","previous","cross","old","new","gutenberg"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    build(a.root,a.previous,a.cross,a.old,a.new,a.gutenberg)
