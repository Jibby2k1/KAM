"""Check archived base articles against the exact ordinal publisher file."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import cohort
from inventory import BASE, INDEX, typed
from native_contract import canon, owner_dir, read_json, require, signed, write_once
from project_rank_history import CORPUS, MANIFEST, SENTENCE_BREAK, article_rows

INVENTORY = "727b7213077c9f1452389ca79de3a26aca355e1575a215f617443ea4df6a1a19"
STUDY = "kam-published-hotpot-base-pool-article-projection-v1"


def base_membership(root, reference):
    memberships, role_queries = {}, {role:set() for role in BASE}
    roles = tuple(BASE)
    bit = {role:1<<i for i,role in enumerate(roles)}
    for role,_,question,ordinals,_ in typed(root):
        role_queries[role].add(question)
        for ordinal in ordinals:
            memberships[ordinal]=memberships.get(ordinal,0)|bit[role]
    counts=Counter()
    for members in memberships.values():
        for role,flag in bit.items():
            counts[role]+=bool(members&flag)
    require(len(memberships)==reference["distinct_base_pool_ordinals"]
            and len(set.union(*role_queries.values()))==reference["distinct_query_ids"]
            and all(counts[role]==reference["roles"][role]["distinct_ordinals"] and
                    len(qs)==reference["roles"][role]["distinct_queries"] for role,qs in role_queries.items()),
            "base pool union differs from the verified inventory")
    keys={role:{cohort.token("id",q) for q in role_queries[role]} for role in roles}
    return memberships,bit,keys


def add_article(title,body,membership,bits,keys):
    sentences=SENTENCE_BREAK.split(body)
    words=cohort.words(body)
    require(bool(words),"an authenticated scored article is empty")
    article=cohort.keys_for(None,None,((title,sentences),))
    article.add(cohort.token("display",cohort.words(title+" "+body)))
    article.add(cohort.token("body",words))
    for role,flag in bits.items():
        if membership&flag:
            keys[role].update(article)
    return len(sentences)


def check_source(index,wanted,memberships,bits,keys):
    manifest=read_json(index/"manifest.json",MANIFEST)
    published=read_json(index/"lexical/completed.json",INDEX)
    require(manifest["source_sha256"]==published["source_sha256"]==CORPUS,"the pinned index corpus differs")
    mask_path=index/"lexical/allowed.npy"
    signed(mask_path,published["mask_sha256"],bytes_out=False)
    mask=np.load(mask_path,allow_pickle=False)
    require(mask.shape==(manifest["total_rows"],) and mask.dtype==np.bool_
            and 0<=wanted[0] and wanted[-1]<len(mask) and bool(np.all(mask[wanted])),
            "a historical base ordinal falls outside the original index mask")
    uri=(index/"lexical/articles.sqlite").resolve().as_uri()+"?mode=ro&immutable=1"
    checked,sentences=0,0
    corpus_path=index/"corpus.parquet"
    descriptor=os.open(corpus_path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(descriptor,"rb") as file, sqlite3.connect(uri,uri=True) as db:
        before=os.fstat(file.fileno())
        require(file_digest(file,"sha256").hexdigest()==CORPUS,"publisher text does not match the frozen source")
        file.seek(0)
        source=pq.ParquetFile(file,pre_buffer=False,memory_map=False,buffer_size=0)
        require(source.metadata.num_rows==manifest["total_rows"],"publisher article ordinal space changed")
        for ordinal,(title,body) in zip(wanted,article_rows(source,db,wanted),strict=True):
            sentences+=add_article(title,body,memberships[ordinal],bits,keys)
            checked+=1
        after=os.fstat(file.fileno())
        require((before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns),
                "publisher file changed during the verified join")
    require(checked==len(wanted),"the publisher join omitted a historical base article")
    return checked,sentences


def run(args):
    require(pa.__version__=="25.0.0","the original owner Parquet runtime is required")
    owner_dir(args.out)
    reference=read_json(args.inventory,INVENTORY)
    require(set(reference["roles"])==set(BASE) and reference["index_sha256"]==INDEX,"base metadata changed")
    memberships,bits,keys=base_membership(args.archives,reference)
    checked,sentences=check_source(args.index,sorted(memberships),memberships,bits,keys)
    projections={}
    for role,files in BASE.items():
        row={"study":"kam-hotpot-bridge-redaction-history-keys-v1","role":role,
             "source_authority_sha256":sorted({CORPUS,MANIFEST,INDEX,INVENTORY,*(pin for _,_,pin in files)}),
             "keys":sorted(keys[role])}
        name=f"{role}.private.json"
        write_once(args.out/name,row)
        projections[role]={"file":name,"sha256":sha256(canon(row)).hexdigest(),"keys":len(row["keys"]),
                           "distinct_ordinals":reference["roles"][role]["distinct_ordinals"]}
    safe={"study":STUDY,"index_sha256":INDEX,"inventory_sha256":INVENTORY,
          "verified_article_ordinals":checked,"sentence_occurrences":sentences,
          "projections":projections,"additional_candidate_exposure_audited":False,
          "article_identifiers_or_text_exported":False,"model_scoring_authorized":False}
    write_once(args.out/"base-projections.safe.json",safe)
    print(sha256(canon(safe)).hexdigest(),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for key in ("archives","index","inventory","out"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    try:
        run(parser.parse_args())
    except (OSError,ValueError,RuntimeError,KeyError,TypeError,sqlite3.Error) as error:
        raise SystemExit(f"Published historical base pool join stopped ({type(error).__name__}).") from None
