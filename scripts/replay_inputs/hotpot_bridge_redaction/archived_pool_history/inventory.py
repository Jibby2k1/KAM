"""Authenticate only the declared existing base pools and count their finite scopes."""
from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
from pathlib import Path

INDEX="f2fd76c51213620335cd423d1bc3226ec261ecb2cec4e1de48eb87e34cbd132d"
BASE={
    "earliest_support_link": (
        ("support_link_v1/eval-0.json",192,"4b11c5de789822171840566484687b7eba6cfe3e4f6525c3cf6c84c83ae938fc"),
        ("support_link_v1/eval-1.json",192,"23b92ac9446e89cb16d4dc140252d2fa3c497a7a40ba524abf8bca5a34c49836"),
        ("support_link_v1/eval-2.json",192,"1136f41796a51781b59b9fbd6032b2851613dc58edb832bf71462e7b14b70bf0"),
        ("support_link_v1/eval-3.json",192,"505bc456235ff78acd182b4dd9040c7560b3775ad2e09ef390f6c99762b1f0d1"),
        ("support_link_v1/fit-0.json",1024,"da71f07de89d6e55aad84172e1359e5bc56fd0cf3ade762a5d58aa7548420753")),
    "native_routing_gate_v1": (
        ("native_routing_gate_v1/pools.json.gz",2560,"2bf0c633957aa56aadb5f9acbf4faa28af4cae91fc9f4bd48a7e2fefd22958f9"),),
    "sequential_fallback_v1": (
        ("sequential_fallback_v1/pools.json.gz",4096,"83f6408b3e21c0fdd3e818083dbcf1296543965203b2bec6049f08d90d9b8273"),),
    "conditioned_union_v1": (
        ("conditioned_union_v1/pools.json.gz",1024,"cec8e5b60c0382a7d415d178c2d093a1856bcd57c09028f7f8e56f6303a1c531"),),
    "multi_anchor_expansion_v1": (
        ("multi_anchor_expansion_v1/pools.json.gz",1024,"6b24e494b62204389c26c7448a436bb8a395c851645bd17d6eb63452eb6b97fe"),),
    "broad_anchor_v1": (
        ("broad_anchor_v1/pools.json.gz",1024,"93de6e902ea79dae8c0eda947e097bac260377877478ae21cdd975715822c9bc"),),
    "dense_hybrid_anchor_v1": (
        ("dense_hybrid_anchor_v1/pools-dense.json.gz",1024,"325c1822d79160ff8d6f1c579bd604d61e5daee1004ef77c1a44174517889605"),
        ("dense_hybrid_anchor_v1/pools-hybrid.json.gz",1024,"5dac15b5560c9659e269928a0d24e98bc1a2ba1d76511099b6faba223e6b004c")),
    "expansion_guard_v1": (
        ("expansion_guard_v1/pools.json.gz",1024,"6a030bc87e994ba7f10d69a2ab242de13580820312759e59f792869dc5eba9a4"),),
}


def typed(root):
    for role,files in BASE.items():
        for path,count,pin in files:
            data=(root/path).read_bytes()
            if sha256(data).hexdigest()!=pin:
                raise ValueError("A published pool archive differs from its commitment")
            archive=json.loads(gzip.decompress(data) if path.endswith(".gz") else data)
            source=archive["rows"]
            if archive["index_sha256"]!=INDEX or len(source)!=count:
                raise ValueError("A frozen pool changed index or denominator")
            rows=source.items() if type(source) is dict else ((row["id"],row["row_ids"]) for row in source)
            observed=set()
            for identifier,ids in rows:
                if (type(identifier) is not str or not identifier or identifier in observed or
                        type(ids) is not list or len(ids)!=64 or any(type(i) is not int or i<0 for i in ids) or len(set(ids))!=64):
                    raise ValueError("A published pool changed its registered membership type")
                observed.add(identifier)
                yield role,path,identifier,ids,pin


def report(root):
    roles={}
    documents=set()
    questions=set()
    for role,path,q,ids,pin in typed(root):
        row=roles.setdefault(role,{"archives":{},"queries":set(),"ordinals":set(),"pools":0})
        row["archives"][path]=pin
        row["queries"].add(q)
        row["ordinals"].update(ids)
        row["pools"]+=1
        documents.update(ids)
        questions.add(q)
    counts={k:{"sources":v["archives"],"distinct_queries":len(v["queries"]),"distinct_ordinals":len(v["ordinals"]),
               "base_pools":v["pools"]} for k,v in roles.items()}
    return {"study":"kam-published-hotpot-base-pool-inventory-v1","index_sha256":INDEX,
            "roles":counts,"distinct_query_ids":len(questions),"distinct_base_pool_ordinals":len(documents),
            "base_pools":sum(v["pools"] for v in roles.values()),
            "added_candidates_audited":False,"article_bodies_opened":False,"model_scoring_authorized":False}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("archive_root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    payload=(json.dumps(report(args.archive_root),sort_keys=True,separators=(",",":"))+"\n").encode()
    with args.output.open("xb") as out:
        out.write(payload)
    print(sha256(payload).hexdigest())
