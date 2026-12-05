"""Replay rank hashes from the exact historical dense retrieval batches."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from native_contract import canon, owner_dir, require, signed, write_once

STUDY="kam-finite-hotpot-refit-rank-history-v1"
FIXTURE="8b85a269cc1d37e0aba2708888f82f1fe3766ef29b5861fb8e691a3356a84da2"
INDEX="f2fd76c51213620335cd423d1bc3226ec261ecb2cec4e1de48eb87e34cbd132d"
MANIFEST="7a32f847921d5d5bae8c894cfc7e341eb7bf9274915549b5b31c5ad3bda5505e"
CONFIG="cac61f83763fd7bf48b8730b1ccbf61f055fdf0dbfea6e5cd8b6d33fc077cf01"
ASSETS="aab5ce41e7ecd50f469a98d81997ba4386ff8717f155bf3bbf945c7d57aceb0d"
GPU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
SHARDS=(
    "1f31efaa57d5605326595f3b1db04e05d3828a573956e8163373f75e852fd01c",
    "235410cb29227ee995ed64f916960777bfa0c5a5cd012373183292ca1511fcbb",
    "2b1f43581d4afa9d76fe9718dc69475be506a2d5797b3b9845a2668328bed087",
    "95dac15a5d56455e0e09c44a04f3846638fc3ec0808efccc65761bbc1071dc71",
    "16a1c9a5738d6576e0f24bfb031aa005b161ba978e58b9053d7719fd6810877b",
    "c4b32acee8f00f7ed07700b9da0024f2d9964f9895e2ffab73ce9adcfc9a2fcb",
    "8aa30651a9d9760068295662683c89b44f43a788fc9e86950ff3a9ba19fbbf96",
    "842e0f11b41504283cb69985da894c80a69b97094f0f65592ed08b76c09770e4",
)
HEX=re.compile(r"[0-9a-f]{64}")


def selected_cases(fixture,shard):
    groups=fixture["rows"]
    require(set(groups)=={"training","test"} and [len(groups[k]) for k in ("training","test")]==[1536,1024],
            "original held and fit question cardinalities differ")
    cases=[{"split":name,"id":row["id"],"question":row["question"]}
           for name,part in groups.items() for row in part]
    require(len({row["id"] for row in cases})==len(cases),"original question IDs repeated")
    return cases[shard::len(SHARDS)]


def archive_keys(archive,cases,shard):
    require(archive["shard"]==shard and archive["shards"]==8 and archive["fixture_sha256"]==FIXTURE and
            archive["index_sha256"]==INDEX and archive["gpu"]==GPU,"archived rank lineage changed")
    keys=[(row["id"],row["split"],row["pool_sha256"]) for row in archive["rows"]]
    require([(q,s) for q,s,_ in keys]==[(row["id"],row["split"]) for row in cases]
            and all(type(v) is str and HEX.fullmatch(v) for _,_,v in keys),"archive rank hashes do not align with original order")
    return keys


def compare(keys,predictions,total):
    rows,counts={},Counter()
    for (identifier,split,pin),rank in zip(keys,predictions,strict=True):
        require(len(rank)==64 and len(set(rank))==64 and all(type(x) is int and 0<=x<total for x in rank),
                "unrecognized ID in reproduced rank list")
        raw=json.dumps(rank,separators=(",",":")).encode()
        exact=sha256(raw).hexdigest()==pin
        counts[f"{split}_archived"]+=1
        counts[f"{split}_exact"]+=int(exact)
        counts[f"{split}_unresolved"]+=int(not exact)
        if exact:
            rows[identifier]={"split":split,"ranked":rank}
    return rows,dict(counts)


def run(args):
    import torch
    from run_kam_fullwiki_native_compare import FullWikiIndex
    from run_kam_natural_feasibility import Encoder

    owner_dir(args.output)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name()==GPU,
            "the original GPU model is required")
    source=args.root/"native_sentence_refit_v1"
    index=args.root/"fullwiki_native_v1"
    conf=index/"support_link_v1/hotpot_fullwiki_native_v1.json"
    signed(index/"lexical/completed.json",INDEX,bytes_out=False)
    signed(args.root/"assets/revisions.json",ASSETS,bytes_out=False)
    cfg=json.loads(signed(conf,CONFIG))
    manifest=json.loads(signed(index/"manifest.json",MANIFEST))
    fixture=json.loads(signed(source/"fixture.json",FIXTURE))
    require(fixture["source_sha256"]==manifest["source_sha256"] and fixture["training_depth"]==fixture["test_depth"]==64,
            "index and fixture lineage differ")
    search=FullWikiIndex(index,manifest,cfg)
    encoder=Encoder(args.root/"assets/encoder",128)
    results={}
    with torch.inference_mode():
        for shard in (args.worker*2,args.worker*2+1):
            cases=selected_cases(fixture,shard)
            archive=json.loads(gzip.decompress(signed(source/f"features-{shard}.json.gz",SHARDS[shard])))
            keys=archive_keys(archive,cases,shard)
            del archive
            query_slab=encoder([r["question"] for r in cases],"query")
            candidates=(search.search("dense",case["question"],query,64)
                        for case,query in zip(cases,query_slab.split(1),strict=True))
            rows,counts=compare(keys,candidates,manifest["total_rows"])
            private={"study":STUDY,"shard":shard,"feature_archive_sha256":SHARDS[shard],
                     "fixture_sha256":FIXTURE,"index_sha256":INDEX,"rows":rows}
            write_once(args.output/f"ranks-{shard}.private.json",private)
            results[str(shard)]={"counts":counts,"private_commitment":sha256(canon(private)).hexdigest(),
                                 "feature_archive_sha256":SHARDS[shard]}
    receipt={"study":STUDY,"worker":args.worker,"job_id":os.environ["SLURM_JOB_ID"],
             "gpu":GPU,"raw_records_exported":False,"fixture_sha256":FIXTURE,"index_sha256":INDEX,"shards":results}
    write_once(args.output/"rank-coverage.safe.json",receipt)
    print(sha256(canon(receipt)).hexdigest(),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--worker",type=int,choices=range(4),required=True)
    try:
        run(parser.parse_args())
    except (OSError,KeyError,TypeError,ValueError,RuntimeError,AssertionError) as error:
        raise SystemExit(f"Historical finite ranking replay stopped ({type(error).__name__}).") from None
