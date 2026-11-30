#!/usr/bin/env python3
"""Freeze native QuALITY answer rotations with their exact common token prefix."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_sufficiency import keyed, read
from prepare_kam_quality_native import ENTRY, MAX_LENGTH, render
from prepare_kam_quality_order_holdout import ORDERS, member, normalized

PROTOCOL="kam-quality-four-branch-v1"
MIN=2048
BOUNDARY=4096
CALIBRATION_PER_BAND=8
BLIND_PER_BAND=24


def common_prefix(rows):
    for i, tokens in enumerate(zip(*rows,strict=True)):
        if len(set(tokens))>1:
            return i
    raise ValueError("All four answer rotations have identical tokens")


def prompts(codec, record, article, partition):
    options=[s.strip() for s in record["options"]]
    if len(options)!=4 or len(set(options))!=4 or not all(options):
        return None
    question=record["question"]
    first=render(codec,article,question,options,ORDERS[0])
    length=len(first)
    if not MIN<=length<=MAX_LENGTH:
        return None
    rows=[first,*[render(codec,article,question,options,order) for order in ORDERS[1:]]]
    if any(len(r)!=length for r in rows):
        return None
    shared=common_prefix(rows)
    if shared<MIN-240 or length-shared>384:
        return None
    prefix=first[:shared]
    suffix=[r[shared:] for r in rows]
    assert all(prefix+s==r for s,r in zip(suffix,rows,strict=True))
    assert len(set(tuple(r) for r in suffix))==4
    assert ("gold_label" in record)==(partition!="test")
    answer=int(record["gold_label"])-1 if partition!="test" else None
    assert answer is None or answer in range(4)
    return {"prefix":prefix,"suffixes":suffix}, {"gold":answer,"hard":bool(record["difficult"]),
        "some_answer_tokens":length-shared,"width":length,"digest":keyed(rows)}


def groups(rows):
    out=defaultdict(list)
    texts={}
    for row in rows:
        aid,article=str(row["article_id"]),row["article"].strip()
        assert texts.setdefault(aid,article)==article
        out[aid].extend(row["questions"])
    return out,texts


def build(work,root,archive,dev_manifest,excluded):
    work.mkdir(parents=True,exist_ok=True)
    dev=read(dev_manifest)
    assert dev["publisher_sha256"]==digest(archive)
    codec, token=load_locked_tokenizer(root)
    assert digest(token)==dev["tokenizer_sha256"]
    inputs,published={},{}
    exclusions=Counter()
    used_ids=set()
    used_hash=set()
    cutoff_ids={str(r["article_id"]) for p in excluded for r in read(p)["selected"]}
    with ZipFile(archive) as packet:
        sources={s:groups(member(packet,ENTRY.removesuffix("dev")+s)) for s in ("dev","train","test")}
    all_prior_articles=set(sources["dev"][0])|cutoff_ids
    prior_hashes={stable(normalized(text)) for _,texts in sources.values()
                  for aid,text in texts.items() if aid in all_prior_articles}
    for partition in ("dev","train","test"):
        table,texts=sources[partition]
        chosen=[]
        for aid in sorted(table,key=lambda a:stable(f"{PROTOCOL}:{partition}:{a}")):
            text=texts[aid]
            h=stable(normalized(text))
            if partition!="dev" and (aid in all_prior_articles or h in prior_hashes or h in used_hash):
                exclusions[f"{partition}-reserved-article"]+=1
                continue
            if aid in used_ids:
                exclusions[f"{partition}-cross-split-duplicate"]+=1
                continue
            bins={}
            for r in sorted(table[aid],key=lambda row:stable(PROTOCOL+row["question_unique_id"])):
                ident=r["question_unique_id"]
                hard=bool(r["difficult"])
                if hard in bins:
                    continue
                pair=prompts(codec,r,text,partition)
                if pair is None:
                    exclusions[f"{partition}-ineligible-question"]+=1
                    continue
                raw,meta=pair
                bins[hard]=({"id":ident,**raw},{"id":ident,"article_id":aid,"original_article_sha256":h,**meta})
                if partition!="train" or len(bins)==2:
                    break
            if bins:
                chosen.extend(bins.values())
                used_ids.add(aid)
                used_hash.add(h)
        if partition!="train":
            size=CALIBRATION_PER_BAND if partition=="dev" else BLIND_PER_BAND
            grouped=[]
            for long in (False,True):
                possible=[row for row in chosen if (row[1]["width"]>BOUNDARY)==long]
                assert len(possible)>=size, (partition,long,len(possible))
                fixed=possible[:size]
                if partition=="dev":
                    # Exercise the largest eligible batch in either width band before the held-out run.
                    largest=max(possible,key=lambda row:row[1]["width"])
                    if all(row[1]["id"]!=largest[1]["id"] for row in fixed):
                        fixed[-1]=largest
                grouped.extend(fixed)
            chosen=grouped
        if partition=="train":
            assert len(chosen)>=75 and len({r[1]["article_id"] for r in chosen})>=38, (partition,len(chosen))
        inputs[partition],published[partition]=map(list,zip(*chosen,strict=True))
    path=work/"four-branch-inputs.json"
    write_json(path,inputs)
    write_json(work/"four-branch-manifest.json",{"protocol":PROTOCOL,"publisher_sha256":digest(archive),
        "tokenizer_sha256":digest(token),"prior_dev_manifest_sha256":digest(dev_manifest),"input_sha256":digest(path),
        "reserved_manifest_sha256":[digest(p) for p in excluded],"orders":ORDERS,"exclusions":exclusions,"cases":published})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("work","root","archive","dev_manifest"):
        p.add_argument(field,type=Path)
    p.add_argument("--exclude",nargs="+",type=Path,required=True)
    a=p.parse_args()
    build(a.work,a.root,a.archive,a.dev_manifest,a.exclude)
