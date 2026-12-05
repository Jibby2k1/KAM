"""Verify added historical articles and merge them into the matching base reservations."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path

import pyarrow as pa

import cohort
from added_inventory import get_sources
from native_contract import canon, owner_dir, read_json, require, write_once
from project_base_history import check_source

ADDED="970a06a994c03a65d119e57168ae3b611f385b97f3aded0e31615a3289da1405"
BASE_RECEIPT="7b2e3754d69cb5719ee75bfb36e6e240de7710b74c119479a3334b1d37a5d516"
STUDY="kam-hotpot-archived-added-pool-projection-v1"


def run(args):
    require(pa.__version__=="25.0.0","the pinned HPG Parquet runtime is required")
    owner_dir(args.out)
    owner_dir(args.base_projection)
    base=read_json(args.base_projection/"base-projections.safe.json",BASE_RECEIPT,private=True)
    inventory=read_json(args.inventory,ADDED)
    roles=tuple(sorted(inventory["roles"]))
    bits={role:1<<i for i,role in enumerate(roles)}
    membership,ordinals,keys={},defaultdict(set),{name:set() for name in roles}
    references=defaultdict(set)
    for role,_,identifier,rows,pin in get_sources(args.archives):
        keys[role].add(cohort.token("id",identifier))
        references[role].add(pin)
        ordinals[role].update(rows)
        for ordinal in rows:
            membership[ordinal]=membership.get(ordinal,0)|bits[role]
    require(len(membership)==inventory["distinct_added_list_ordinals"] and
            all(len(ordinals[k])==inventory["roles"][k]["total_added_list_ordinals"]
                and len(keys[k])==inventory["roles"][k]["query_count"] for k in roles),
            "replayed additional list census differs from its inventory")
    total,sentences=check_source(args.index,sorted(membership),membership,bits,keys)
    merged={}
    for role in roles:
        old_entry=base["projections"][role]
        original=read_json(args.base_projection/old_entry["file"],old_entry["sha256"],private=True)
        require(original["study"]=="kam-hotpot-bridge-redaction-history-keys-v1" and
                original["role"]==role and len(original["keys"])==old_entry["keys"],
                "the base reservation is outside the matching archive role")
        old=set(original["keys"])
        new=old|keys[role]
        name=old_entry["file"]
        row={"study":original["study"],"role":role,"keys":sorted(new),
             "source_authority_sha256":sorted(set(original["source_authority_sha256"])|
                                              references[role]|{ADDED,BASE_RECEIPT})}
        write_once(args.out/name,row)
        merged[role]={"file":name,"merged_keys":len(new),"new_keys":len(new)-len(old),
                      "sha256":sha256(canon(row)).hexdigest()}
    result={"study":STUDY,"verified_added_ordinals":total,"sentence_occurrences":sentences,
            "merged_projections":merged,"inventory_sha256":ADDED,"base_projection_sha256":BASE_RECEIPT,
            "article_identifiers_or_text_exported":False,"model_scoring_authorized":False}
    write_once(args.out/"added-projections.safe.json",result)
    print(sha256(canon(result)).hexdigest(),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for key in ("archives","index","inventory","base-projection","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    try:
        run(parser.parse_args())
    except (OSError,TypeError,KeyError,ValueError,RuntimeError) as error:
        raise SystemExit(f"Verified added article join stopped ({type(error).__name__}).") from None
