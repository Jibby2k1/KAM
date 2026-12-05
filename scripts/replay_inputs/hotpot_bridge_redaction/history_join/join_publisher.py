"""Reserve the publisher contexts around known historical HotpotQA IDs."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from hashlib import file_digest, sha256
import os
from pathlib import Path
import stat

import pyarrow as pa
import pyarrow.parquet as pq

import cohort
from native_contract import HEX, canon, owner_dir, read_json, require, signed, write_once

STUDY = "kam-hotpot-binding-publisher-context-join-v1"
ROLE = "later_binding_and_native_latent"
PARTIAL = "326786044606fbbecb28f05df46f0f1a71c1c9ca908242bd31ba182f1962b74d"
EXPECTED_IDS = 4080
PUBLISHER = {
    "train-0": (165624177, "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68", 45224),
    "train-1": (166162479, "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f", 45223),
    "validation": (27452575, "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6", 7405),
}
COHORT = "d10e5a4a28a54ff58a21455950965d55c2969efd7a5051fcf8580fbebf307001"


def fingerprint(obj):
    return sha256(canon(obj)).hexdigest()


def shape(value):
    return (type(value) is list and all(type(item) is str and HEX.fullmatch(item) for item in value)
            and value==sorted(set(value)))


def scan(reader, known):
    matches, seen, prior = [], set(), set()
    for batch in reader.iter_batches(columns=["id"], batch_size=8192, use_threads=False):
        for identifier in batch.column(0).to_pylist():
            require(type(identifier) is str and bool(identifier) and identifier not in seen,
                    "the source ID projection is not unique")
            item = cohort.token("id",identifier)
            if item in known:
                matches.append((len(seen),item))
                prior.add(item)
            seen.add(identifier)
    require(len(seen)==reader.metadata.num_rows and len(prior)==len(matches),"ID pass missed a row or duplicated a match")
    recovered, direct = set(), set()
    counts=Counter(dict.fromkeys(("contexts","context_articles","context_sentences",
                                 "original_question_hash_recovered","direct_display_rows"),0))
    positions=[position for position,_ in matches]
    offset=0
    previous=0
    for group in range(reader.num_row_groups):
        end = offset+reader.metadata.row_group(group).num_rows
        stop = bisect_left(positions,end,lo=previous)
        if stop>previous:
            subset=reader.read_row_group(group, columns=["id","question","context"], use_threads=False)
            subset=subset.take(pa.array([index-offset for index in positions[previous:stop]],type=pa.int64()))
            for row,(_,expected) in zip(subset.to_pylist(),matches[previous:stop],strict=True):
                require(cohort.token("id",row["id"])==expected,"matched source ID changed during readback")
                context=row["context"]
                docs=list(zip(context["title"],context["sentences"],strict=True))
                require(bool(docs) and all(type(title) is str and type(sentences) is list
                                          and all(type(sentence) is str for sentence in sentences)
                                          for title,sentences in docs),"publisher context had an invalid layout")
                counts["contexts"]+=1
                counts["context_articles"]+=len(docs)
                counts["context_sentences"]+=sum(len(sentences) for _,sentences in docs)
                question=cohort.token("question",cohort.words(row["question"]))
                counts["original_question_hash_recovered"]+=question in known
                recovered.update(cohort.keys_for(row["id"],row["question"],docs))
                for title,sentences in docs:
                    body=cohort.words(" ".join(sentences))
                    original_display=cohort.token("display",cohort.words(title+" "+body))
                    if body and original_display in known:
                        direct.add(original_display)
                        counts["direct_display_rows"]+=1
        offset,previous=end,stop
    require(previous==len(matches) and counts["contexts"]==len(matches),"publisher join did not recover each selected row")
    return {"matched_ids":sorted(prior),"reserve_keys":sorted(recovered),"direct_displays":sorted(direct),
            "counts":dict(counts)}


def projection(path,name,known):
    size, digest,n = PUBLISHER[name]
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as handle:
        before=os.fstat(handle.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_size==size
                and file_digest(handle,"sha256").hexdigest()==digest,"publisher source digest changed")
        handle.seek(0)
        reader=pq.ParquetFile(handle,pre_buffer=False,memory_map=False,buffer_size=0)
        require(reader.metadata.num_rows==n,
                "publisher source row count changed")
        output=scan(reader,known)
        after=os.fstat(handle.fileno())
        require((before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns),
                "publisher source changed during the join")
    return {"study":STUDY,"shard":name,"publisher_sha256":digest,"publisher_rows":n,"partial":PARTIAL,**output}


def summarize(projections, known):
    ids,reserve,direct = set(),set(),set()
    rows = {}
    for key,val in projections.items():
        require(val["study"]==STUDY and val["shard"]==key and val["partial"]==PARTIAL
                and val["publisher_sha256"]==PUBLISHER[key][1] and val["publisher_rows"]==PUBLISHER[key][2]
                and all(shape(val[k]) for k in ("matched_ids","reserve_keys","direct_displays")),
                "wrong publisher projection authority")
        local=set(val["matched_ids"])
        require(not (ids & local) and local<=known and local<=set(val["reserve_keys"]) and
                set(val["direct_displays"])<=known and val["counts"]["contexts"]==len(local),
                "the same historical identity joined more than once or escaped its commitment")
        ids.update(local)
        reserve.update(val["reserve_keys"])
        direct.update(val["direct_displays"])
        rows[key]={"publisher_rows":val["publisher_rows"],"publisher_sha256":val["publisher_sha256"],
                   "matched_ids":len(local),"exact_full_display_keys":len(val["direct_displays"]),**val["counts"]}
    require(len(ids)<=EXPECTED_IDS,"more identities joined than exist in the registration")
    return {"study":STUDY,"status":"publisher_context_projection_only","partial":PARTIAL,
            "expected_history_ids":EXPECTED_IDS,"exact_matched_history_ids":len(ids),
            "all_publisher_shards_checked":set(projections)==set(PUBLISHER),
            "all_history_ids_matched":len(ids)==EXPECTED_IDS,
            "reserve_keys_added":len(reserve-known),"publisher_reserve_keys":len(reserve),
            "previous_keys":len(known),"unique_exact_full_display_keys":len(direct),
            "per_shard":rows,"raw_records_exported":False,"model_scoring_authorized":False},reserve


def run(args):
    signed(Path(cohort.__file__),COHORT,bytes_out=False)
    owner_dir(args.out)
    partial=read_json(args.partial,PARTIAL,private=True)
    require(partial["study"]=="kam-hotpot-bridge-redaction-history-keys-v1" and partial["role"]==ROLE
            and shape(partial["keys"]) and len(partial["keys"])==34424,"partial projection identity changed")
    known=set(partial["keys"])
    if args.phase=="validation":
        require(pa.__version__=="20.0.0","the pinned local publisher runtime changed")
        proj = projection(args.validation,"validation",known)
        safe,_=summarize({"validation":proj},known)
        write_once(args.out/"dev-join.private.json",proj)
        safe["private_projection_sha256"]=fingerprint(proj)
        write_once(args.out/"dev-join.safe.json",safe)
    else:
        require(pa.__version__=="25.0.0","the pinned HPG publisher runtime changed")
        dev=read_json(args.dev,args.dev_sha,private=True)
        projections={"validation":dev}
        for name,path in (("train-0",args.train_0),("train-1",args.train_1)):
            projections[name]=projection(path,name,known)
        safe,reserve=summarize(projections,known)
        combined={"study":partial["study"],"role":ROLE,
                  "source_authority_sha256":sorted(set(partial["source_authority_sha256"])|
                                                    {row[1] for row in PUBLISHER.values()}|
                                                    {PARTIAL,args.dev_sha}),
                  "keys":sorted(known|reserve)}
        write_once(args.out/"expanded-binding-history.private.json",combined)
        safe["private_projection_sha256"]=fingerprint(combined)
        safe["dev_projection_sha256"]=args.dev_sha
        write_once(args.out/"expanded-binding-history.safe.json",safe)
    print(fingerprint(safe),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="phase",required=True)
    dev=sub.add_parser("validation")
    train=sub.add_parser("union")
    for parser in (dev,train):
        parser.add_argument("--partial",type=Path,required=True)
        parser.add_argument("--out",type=Path,required=True)
    dev.add_argument("--validation",type=Path,required=True)
    for name in ("train-0","train-1","dev"):
        train.add_argument("--"+name,type=Path,required=True)
    train.add_argument("--dev-sha",required=True)
    try:
        run(cli.parse_args())
    except (OSError,KeyError,TypeError,ValueError,RuntimeError) as error:
        raise SystemExit(f"Historical context join stopped ({type(error).__name__}).") from None
