"""Join exact recovered historical ordinals to the publisher Parquet and lexical store."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path
import re
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import cohort
from native_contract import canon, owner_dir, read_json, require, signed, write_once
from replay_rank import FIXTURE, INDEX, MANIFEST, SHARDS, STUDY as RANK, selected_cases

STUDY="kam-finite-hotpot-refit-article-history-v1"
CORPUS="23975eb1ce371778a38b49a4cc0ca23998b4e1979ee31d02b3032a3e0cd5d62e"
SENTENCE_BREAK=re.compile(r'(?<=[.?!])\s+(?=[A-Z0-9"“])')


def article_rows(source, connection, wanted):
    offset=0
    left=0
    for group in range(source.num_row_groups):
        stop=offset+source.metadata.row_group(group).num_rows
        right=bisect_left(wanted,stop,lo=left)
        if right>left:
            actual=source.read_row_group(group,columns=["title","text"],use_threads=False)
            ordinals=wanted[left:right]
            selected=actual.take(pa.array([i-offset for i in ordinals],type=pa.int64()))
            for ordinal,row in zip(ordinals,selected.to_pylist(),strict=True):
                sql=connection.execute("SELECT title,body FROM docs WHERE id=?",(ordinal,)).fetchone()
                require(type(sql) is tuple and sql==(row["title"],row["text"]),
                        "lexical article bytes differ from the ordinal source row")
                yield sql
        left,offset=right,stop
    require(left==len(wanted),"publisher row groups omitted a recovered ordinal")


def verify_receipts(args,fixture):
    reg=read_json(args.registry,args.registry_sha,private=True)
    require(reg["study"]==RANK+"-registry" and set(reg["workers"])==set(map(str,range(4))),
            "rank registry has the wrong worker coverage")
    total,documents,query_keys=Counter(),set(),set()
    for worker,entry in sorted(reg["workers"].items()):
        number=int(worker)
        job=entry["job"]
        require(type(job) is str and job.isdigit(),"invalid confirmed raw job identity")
        directory=args.rank_stage/"results"/f"worker-{worker}-{job}"
        owner_dir(directory)
        receipt=read_json(directory/"rank-coverage.safe.json",entry["receipt_sha256"],private=True)
        require((receipt["study"],receipt["worker"],receipt["job_id"],receipt["fixture_sha256"],receipt["index_sha256"])
                ==(RANK,number,job,FIXTURE,INDEX),"a worker is outside the exact rank registration")
        require(set(receipt["shards"])=={str(number*2),str(number*2+1)},"worker shard layout differs")
        for shard,s in sorted(receipt["shards"].items()):
            index=int(shard)
            body=read_json(directory/f"ranks-{shard}.private.json",s["private_commitment"],private=True)
            require((body["study"],body["shard"],body["fixture_sha256"],body["index_sha256"],body["feature_archive_sha256"])
                    ==(RANK,index,FIXTURE,INDEX,SHARDS[index]),"private ordinal commitment has wrong lineage")
            cases={row["id"]:row for row in selected_cases(fixture,index)}
            exact,denom=Counter(),Counter()
            for q in cases.values():
                denom[q["split"]]+=1
                query_keys.update(cohort.keys_for(q["id"],q["question"],()))
            for identifier,row in body["rows"].items():
                split=row["split"]
                rank=row["ranked"]
                require(cases[identifier]["split"]==split and len(rank)==len(set(rank))==64,
                        "private accepted rank rows exceed their authenticated case role")
                exact[split]+=1
                documents.update(rank)
            for split in denom:
                checks={f"{split}_archived":denom[split],f"{split}_exact":exact[split],
                        f"{split}_unresolved":denom[split]-exact[split]}
                require(all(s["counts"][k]==v for k,v in checks.items()),"rank coverage totals changed")
            total.update(s["counts"])
    return total,documents,query_keys


def run(args):
    require(pa.__version__=="25.0.0","exact owner Parquet runtime required")
    owner_dir(args.out)
    owner_dir(args.rank_stage)
    root=args.root
    index=root/"fullwiki_native_v1"
    fixture=json.loads(signed(root/"native_sentence_refit_v1/fixture.json",FIXTURE))
    manifest=json.loads(signed(index/"manifest.json",MANIFEST))
    index_meta=json.loads(signed(index/"lexical/completed.json",INDEX))
    require(manifest["source_sha256"]==index_meta["source_sha256"]==CORPUS,"Wikipedia source pin changed")
    mask=index/"lexical/allowed.npy"
    signed(mask,index_meta["mask_sha256"],bytes_out=False)
    allowed=np.load(mask,allow_pickle=False)
    counts,documents,keys=verify_receipts(args,fixture)
    require(documents and allowed.shape==(manifest["total_rows"],) and allowed.dtype==np.bool_ and
            all(type(word) is int and 0<=word<len(allowed) and allowed[word] for word in documents),
            "the recovered lists include an inadmissible ordinal")
    record=0
    sentence_total=0
    sql_path=index/"lexical/articles.sqlite"
    uri=sql_path.resolve().as_uri()+"?mode=ro&immutable=1"
    with sqlite3.connect(uri,uri=True) as db, (index/"corpus.parquet").open("rb") as handle:
        before=os.fstat(handle.fileno())
        require(file_digest(handle,"sha256").hexdigest()==CORPUS,"Wikipedia publisher Parquet bytes changed")
        handle.seek(0)
        source=pq.ParquetFile(handle,pre_buffer=False,memory_map=False,buffer_size=0)
        require(source.metadata.num_rows==manifest["total_rows"],"Wikipedia source ordinal space changed")
        for title,body in article_rows(source,db,sorted(documents)):
            sentences=SENTENCE_BREAK.split(body)
            record+=1
            sentence_total+=len(sentences)
            keys.update(cohort.keys_for(None,None,((title,sentences),)))
            keys.add(cohort.token("display",cohort.words(title+" "+body)))
            keys.add(cohort.token("body",cohort.words(body)))
        after=os.fstat(handle.fileno())
        require((before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns),
                "Wikipedia source changed during readback")
    require(record==len(documents),"the recovered document count changed during source joins")
    combined={"study":"kam-hotpot-bridge-redaction-history-keys-v1","role":"native_sentence_refit_v1",
              "source_authority_sha256":sorted({args.registry_sha,FIXTURE,INDEX,MANIFEST,CORPUS,*SHARDS}),
              "keys":sorted(keys)}
    safe={"study":STUDY,"ranks":dict(counts),"recovered_unique_ordinals":record,
          "archive_sentence_split_count":sentence_total,"reservation_keys":len(keys),
          "corpus_sha256":CORPUS,"rank_registry_sha256":args.registry_sha,
          "role_complete_for_finite_candidate_scope":all(counts[k]==0 for k in ("training_unresolved","test_unresolved")),
          "private_projection_sha256":sha256(canon(combined)).hexdigest(),
          "raw_records_exported":False,"model_scoring_authorized":False}
    write_once(args.out/"rank-history.private.json",combined)
    write_once(args.out/"rank-history.safe.json",safe)
    print(sha256(canon(safe)).hexdigest(),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    cli=ArgumentParser(description=__doc__)
    for key in ("root","rank-stage","registry","out"):
        cli.add_argument(f"--{key}",type=Path,required=True)
    cli.add_argument("--registry-sha",required=True)
    try:
        run(cli.parse_args())
    except (OSError,ValueError,RuntimeError,KeyError,TypeError,sqlite3.Error) as error:
        raise SystemExit(f"Historical ordinal join stopped ({type(error).__name__}).") from None
