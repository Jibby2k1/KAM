"""Qualify new source documents and freeze native and intervention inventories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from distant_bank import LONG, audit, make_bank
from materialize import window_digests
from prepare_capacity import exclusions
from prepare_fiber import historical_text, new_fed
from prepare_width import book, collapse, exact_overlap

TOKEN_CLASSES=("whitespace","lower","capital","number","other")
COUNT_DEV={"fed-20260128","fed-20261028","pg-arnim","pg-howells"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True)+"\n")


def tokens_in_turns(item):
    for part in sorted(item["Items"], key=lambda x:int(x["OrderInSection"] or 0)):
        if part["ItemType"]=="Contribution" and part["Value"]:
            text=BeautifulSoup(part["Value"],"html.parser").get_text(" ",strip=True)
            if text:
                yield text
    for child in item["ChildDebates"]:
        yield from tokens_in_turns(child)


def detail(path, row):
    obj=read(path)
    assert obj["Overview"]["Date"].startswith(row["date"])
    assert obj["Overview"]["ExtId"].lower()==row["root"].lower()
    choices=[]
    for child in obj["ChildDebates"]:
        meta=child["Overview"]
        if meta["HRSTag"] in ("hs_3MainHdg","hs_3OralAnswers","hs_2BusinessWODebate"):
            continue
        turns=list(tokens_in_turns(child))
        body=collapse(" ".join(turns))
        choices.append((len(body.encode()),meta["ExtId"],body,
                        dict(section=meta["Title"],section_id=meta["ExtId"],turns=len(turns),
                             source_date=row["date"],last_updated=obj["Overview"]["ContentLastUpdated"])))
    assert choices,path
    _,_,body,meta=max(choices,key=lambda x:(x[0],x[1]))
    assert meta["turns"]>=12,path
    return body,meta


def classify(tok):
    out=np.full(tok.get_vocab_size(),4,dtype=np.uint8)
    for label,index in tok.get_vocab().items():
        token=label.lstrip("ĠĊĉč")
        if not token:
            out[index]=0
        elif token[0].isdigit():
            out[index]=3
        elif token[0].isascii() and token[0].isalpha():
            out[index]=2 if token[0].isupper() and label.startswith("Ġ") else 1
    return out


def previous_sources(fiber):
    width=fiber.parent
    yield from historical_text(width)
    previous=read(fiber/"sources.json")["domains"]
    roster=read(fiber/"held-roster.json")
    for key,row in previous.items():
        src=fiber/"raw"/roster[key]["file"]
        assert sha(src)==row["source"]
        yield key,(new_fed(src) if row["genre"]=="press" else book(src))


def prepare(base,fiber,work):
    port=fiber.parent.parent.parent.parent
    regime=port.parent
    context=regime.parent
    tokenizer=base/"subword-occurrence-write/model/tokenizer.json"
    tok=Tokenizer.from_file(str(tokenizer))
    neo=Tokenizer(BPE.from_file(str(port/"gpt-neo/vocab.json"),str(port/"gpt-neo/merges.txt")))
    neo.pre_tokenizer=ByteLevel(add_prefix_space=False)
    neo.add_special_tokens(["<|endoftext|>"])
    def encode(txt):
        return np.asarray(tok.encode(txt,add_special_tokens=False).ids,np.int32)
    inherited={key:encode(txt) for key,txt in previous_sources(fiber)}
    old,historic=exclusions(base,context,regime,tok)
    old.update(window_digests(inherited))
    kinds=classify(tok)
    np.save(work/"token-classes.npy",kinds,allow_pickle=False)
    count_path=work/"count-tape.npz"
    assert COUNT_DEV <= set(inherited)
    np.savez_compressed(count_path,**{k:v.astype(np.uint16) for k,v in inherited.items()})
    write(work/"count-registry.json",dict(tape=sha(count_path),dev=sorted(COUNT_DEV),
                                         train=sorted(set(inherited)-COUNT_DEV)))
    holdouts={}
    rejected={}
    counts={"debates":0,"books":0}
    for key,row in read(work/"held-roster.json").items():
        src=work/"raw"/row["raw"]
        if row["kind"]=="hansard":
            txt,meta=detail(src,row)
            meta["sitting_sha256"]=sha(work/"raw"/f"sitting-{row['date']}.json")
        else:
            txt=book(src)
            title=next(line.split(":",1)[1].strip() for line in src.read_text(encoding="utf-8-sig").splitlines()
                       if line.startswith("Title:"))
            meta=dict(title=title,edition=row["gutenberg_id"])
        ids=encode(txt)
        np.testing.assert_array_equal(ids,neo.encode(txt,add_special_tokens=False).ids)
        hist=window_digests({key:ids})
        duplicates=len(hist&old)
        info=dict(url=row["url"],family=row["family"],raw_sha256=sha(src),tokens=len(ids),
                  historic_windows=len(hist),historic_overlap=duplicates,source=meta)
        if duplicates:
            rejected[key]=info
            continue
        start=1024 if row["kind"]=="book" else LONG
        seed=int.from_bytes(hashlib.sha256(("distant-dec05/"+key).encode()).digest()[:8],"big")
        chosen=np.sort(np.random.default_rng(seed).choice(np.arange(start,len(ids)),1024,replace=False))
        x=ids[chosen[:,None]+np.arange(-LONG,0)].astype(np.uint16)
        overlaps=exact_overlap([v.astype(np.uint16) for v in inherited.values()],{r[-128:].tobytes() for r in x})
        if overlaps:
            rejected[key]={**info,"exact_prefix_overlap":len(overlaps)}
            continue
        banks=make_bank(ids,chosen,kinds)
        checks=audit(ids,chosen,kinds,banks)
        dest=work/f"tape-{key}.npz"
        np.savez_compressed(dest,x=x,y=ids[chosen].astype(np.uint16),**banks)
        audits={label:dict(valid=int((values[...,2]>0).sum()),distant=int((values[...,1]>128).sum()),
                           substituted=int((values[...,0]!=values[...,3]).sum()))
                for label,values in banks.items()}
        holdouts[key]={**info,"targets":len(chosen),"sha256":sha(dest),"causal_checks":checks,
                       "exact_prefix_overlap":0,"inventory":audits}
        counts[row["family"]]+=1
        print(key, len(ids), audits["full"],flush=True)
    assert all(v>=5 for v in counts.values()),(counts,rejected)
    write(work/"sources.json",dict(domains=holdouts,rejected=rejected,counts=counts,
                                  earlier_receipts=historic,earlier_fiber=sha(fiber/"sources.json"),
                                  tokenizer=sha(tokenizer),classes=sha(work/"token-classes.npy"),
                                  count_registry=sha(work/"count-registry.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("base","fiber","work"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    prepare(a.base,a.fiber,a.work)
