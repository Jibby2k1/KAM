"""Check typed, additional-candidate lists against the archived base pools."""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from inventory import INDEX,typed

EXTRA={
    "conditioned_union_v1": (
        ("replay.json.gz",1024,"f809bb4a447995f3964eec1f486f4b254985a3377bc9830ce8d556f49b1e5daf"),),
    "multi_anchor_expansion_v1": (
        ("replay.json.gz",1024,"3f4a6903ea26a5dae25f4ec99442c57e32fddfc80746c3dd27885eb00fc9a33a"),),
    "broad_anchor_v1": (
        ("affinity-replay.json.gz",1024,"0c756111e7774dc508e83e2c4dccb4faca5828ecc46636f5ba02c00ae2637b3e"),
        ("replay.json.gz",1024,"d0e6eb54d353702d0c198ed700fbcdb0714481794c28a45e8c22c6ada62b8ac2")),
    "dense_hybrid_anchor_v1": (
        ("dense-affinity-replay.json.gz",1024,"e529130c4fccabd5e4388531b62f0b3baa6d5a8249cfa10814fbef4cc138aefd"),
        ("dense-broad-replay.json.gz",1024,"58aff30309396c732b35d109b86d59237e5baf6a30753c8011fdc8ea5fc615fe"),
        ("hybrid-affinity-replay.json.gz",1024,"359710385c8929c2c1963492b9d7cf667fd9e10dbc251e1fc769c25b74e3b591"),
        ("hybrid-broad-replay.json.gz",1024,"d2932a05a4e722bcd616784c1806e5e56d83f48f4a125c91f8e6c4c1461dfabe")),
    "expansion_guard_v1": (
        ("replay.json.gz",1024,"1891aaba4cee96183247fa68204d7460ac57bc8d7e16dc801e3a6db68a3ca74b"),
        ("training-replay.json.gz",3072,"2b49ad4ab192aecfb7514d29bcf10bf8e19ad1c1e31c58e4f8cb052acac54bf8")),
}


def digest(items):
    return sha256(json.dumps(items,separators=(",",":")).encode()).hexdigest()


def get_sources(root):
    base=defaultdict(dict)
    for _role,_archive,identifier,rows,pin in typed(root):
        base[pin][identifier]=rows
    for role,archives in EXTRA.items():
        for path,n,pin in archives:
            source=(root/role/path).read_bytes()
            if sha256(source).hexdigest()!=pin:
                raise ValueError("An archived expansion changed exact bytes")
            parts=json.loads(gzip.decompress(source))
            seen=set()
            for part in parts:
                if part["index_sha256"]!=INDEX or part["pools_sha256"] not in base:
                    raise ValueError("An expansion uses an unverified base index or pool artifact")
                check=base[part["pools_sha256"]]
                for row in part["rows"]:
                    q=row["id"]
                    if q in seen or digest(check[q])!=row["pool_hash"]:
                        raise ValueError("Expanded rows do not align with the exact base order")
                    seen.add(q)
                    field="added" if role=="multi_anchor_expansion_v1" else "corpus_hits"
                    groups=row[field]
                    if field=="added":
                        if set(groups)!={"unconditioned","anchors_1","anchors_2","anchors_4"}:
                            raise ValueError("The archived four anchor expansions changed")
                    else:
                        expected={"conditioned_union"}|({"unconditioned_union"} if role=="conditioned_union_v1" else set())
                        if set(groups)!=expected:
                            raise ValueError("The archived corpus-search roles changed")
                    if any(type(items) is not list or len(items)!=64 or
                           len(set(items))!=64 or any(type(i) is not int or i<0 for i in items)
                           for items in groups.values()):
                        raise ValueError("An added list has invalid ordinal geometry")
                    yield role,path,q,{i for values in groups.values() for i in values},pin
            if len(seen)!=n:
                raise ValueError("An archived expansion changed its question count")


def inventory(root):
    base=defaultdict(set)
    for role,_path,_q,ids,_pin in typed(root):
        base[role].update(ids)
    old=set.union(*base.values())
    roles={}
    total=set()
    for role,path,q,values,pin in get_sources(root):
        branch=roles.setdefault(role,{"sources":{},"questions":set(),"ordinals":set()})
        branch["sources"][path]=pin
        branch["questions"].add(q)
        branch["ordinals"].update(values)
        total.update(values)
    return {"study":"kam-hotpot-archived-added-memberships-v1","index_sha256":INDEX,
            "roles":{role:{"sources":v["sources"],"query_count":len(v["questions"]),
                           "total_added_list_ordinals":len(v["ordinals"]),
                           "ordinals_outside_same_role_base":len(v["ordinals"]-base[role])}
                     for role,v in roles.items()},
            "ordinals_outside_all_eight_base_roles":len(total-old),
            "distinct_added_list_ordinals":len(total),"answer_outcomes_used":False,
            "article_bodies_opened":False,"model_scoring_authorized":False}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    raw=(json.dumps(inventory(args.root),sort_keys=True,separators=(",",":"))+"\n").encode()
    with args.output.open("xb") as file:
        file.write(raw)
    print(sha256(raw).hexdigest())
