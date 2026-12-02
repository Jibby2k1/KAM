"""Join a bounded hashed candidate set to the protected original archive in place."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from extract_archive_titles import COUNTS, HEAD, MANIFEST, fold


QUARTERS=("Q1","Q2","Q3","Q4")
DOMAIN="kam-original-wiki-archive-title-join-v1"
HEX=re.compile(r"[0-9a-f]{64}")


def title_hash(folded):
    return sha256((DOMAIN+"\x1f"+folded).encode()).hexdigest()


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def checked_json(path,pin):
    value=path.read_bytes()
    require(digest(value)==pin,"Registered aggregate artifact digest mismatch")
    return json.loads(value)


def anchor_archive_title_hashes(root):
    meta=checked_json(root/"token-manifest.json",MANIFEST)
    result={}
    out_pins={}
    for split,n in COUNTS.items():
        name="wiki-"+split
        p=root/"corpus"/(name+".bin")
        raw=p.read_bytes()
        pin=meta[name]["source_sha256"]
        require(digest(raw)==pin,"Protected original corpus commitment mismatched")
        original=[part for part in raw.decode("utf-8").split("\n\x00\n") if part.strip()]
        require(len(original)==n,"Protected original corpus document count changed")
        rows=[]
        for item in original:
            hit=next((h for s in item.splitlines() if (h:=HEAD.fullmatch(s))),None)
            require(hit is not None,"Original native archive article heading absent")
            rows.append(title_hash(fold(hit.group(1))))
        result[split]=set(rows)
        out_pins[name]=pin
    return result,out_pins


def validate_candidates(raw):
    require(set(raw)=={"study","title_hash_domain","quarters"} and raw["title_hash_domain"]==DOMAIN
            and raw["study"]=="kam-mature-wikipedia-exact-history-census-v1"
            and set(raw["quarters"])==set(QUARTERS),"Unexpected private candidate commitment geometry")
    used=set()
    for q in QUARTERS:
        inputs=raw["quarters"][q]
        require(0<=len(inputs)<=16,"Unbounded candidate quarter")
        for group in inputs:
            require(isinstance(group,list) and 1<=len(group)<=256 and group==sorted(set(group))
                    and all(type(x) is str and HEX.fullmatch(x) for x in group),
                    "Candidate digest set is ambiguous or unbounded")
            require(not used.intersection(group),"Candidate groups contain a cross-family alias repeat")
            used.update(group)
    return raw["quarters"]


def count_overlap(candidates,old):
    scope=set().union(*old.values())
    result={}
    for quarter,groups in candidates.items():
        count=Counter()
        for group in groups:
            if not scope.intersection(group):
                continue
            count["any_original_archive_split"]+=1
            for split,titles in old.items():
                count[split]+=int(bool(titles.intersection(group)))
        result[quarter]={"candidate_groups":len(groups),"matching_candidate_groups":dict(+count),
                         "candidate_groups_not_matching_a_scanned_title":len(groups)-count["any_original_archive_split"]}
    return result


def main(args):
    packet=validate_candidates(checked_json(args.candidate_hash_set,args.candidates_sha256))
    native,pins=anchor_archive_title_hashes(args.anchor)
    counts=count_overlap(packet,native)
    report={"study":"kam-mature-wikipedia-exact-history-census-v1",
            "original_anchor_token_manifest_sha256":MANIFEST,"verified_native_article_sources_sha256":pins,
            "original_archive_document_counts":COUNTS,"candidate_hash_set_sha256":args.candidates_sha256,
            "observation_scope":"Exact normalized titles across three pinned prepared Wiki archives",
            "candidate_alias_counts_by_quarter":counts,
            "six_remaining_candidate_groups_per_quarter":all(
                x["candidate_groups_not_matching_a_scanned_title"]>=6 for x in counts.values()),
            "no_archive_body_or_title_names_exported":True,"no_model_data_or_checkpoints_loaded":True}
    encoded=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    with args.output.open("xb") as stream:
        stream.write(encoded)
    args.output.chmod(0o600)
    print("Completed in-place count-only original title join. Receipt SHA-256",digest(encoded))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for field in ("anchor","candidate-hash-set","output"):
        parser.add_argument("--"+field,required=True,type=Path)
    parser.add_argument("--candidates-sha256",required=True)
    main(parser.parse_args())
