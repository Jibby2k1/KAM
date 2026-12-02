"""Shared exact bucket, wire, and replay commitment checks for E164."""
from bisect import bisect_left
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re


HERE=Path(__file__).resolve().parent
HEX=re.compile(r"[0-9a-f]{64}\Z")


def require(cond,reason):
    if not cond:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def checked(path,pin):
    payload=path.read_bytes()
    require(sha256(payload).hexdigest()==pin,"Pinned file differs for "+path.name)
    return json.loads(payload)


def write(path,value,sync=False):
    import os
    with path.open("x") as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)
        f.write("\n")
        if sync:
            f.flush()
            os.fsync(f.fileno())
    return digest(path)


def key(triple):
    return "-".join(map(str,triple))


def plan():
    return read(HERE/"plan.json")


def validate_public(meta,cfg):
    records=meta["width_buckets"]
    require(HEX.fullmatch(meta["held_wire_sha256"]) and records and
            all(set(r)=={"ceiling","rows","max_target_tokens"} for r in records),
            "No frozen width census and private wire commitment")
    ceilings=[x["ceiling"] for x in records]
    require(ceilings==sorted(set(ceilings)) and all(c in cfg["bucket_ceilings"] for c in ceilings),
            "Public shape buckets do not match the frozen scheme")
    require(sum(r["rows"] for r in records)==cfg["rows"] and
            all(type(r["rows"]) is int and r["rows"]>0 and type(r["max_target_tokens"]) is int and
                0<r["max_target_tokens"]<=r["ceiling"]<=cfg["context_native_limit"] for r in records),
            "Invalid public width accounting")
    return records


def bucket_for(width,cfg):
    bounds=cfg["bucket_ceilings"]
    i=bisect_left(bounds,width)
    require(0<width and i<len(bounds),"Unformatted input exceeds registered native context")
    return bounds[i]


def validate_wire(panel,meta,cfg,vocab):
    require(isinstance(panel,list) and len(panel)==cfg["rows"],"Complete original denominator required")
    by_shape={r["ceiling"]:[] for r in validate_public(meta,cfg)}
    for i,row in enumerate(panel):
        require(set(row)=={"id","context","target"} and type(row["id"]) is int and row["id"]==i
                and isinstance(row["context"],list) and isinstance(row["target"],list)
                and row["context"] and row["target"] and
                all(type(k) is int and 0<=k<vocab for k in row["context"]+row["target"]),
                "Wrong original row order, teacher-forced target or token type")
        b=bucket_for(len(row["context"])+len(row["target"])-1,cfg)
        require(b in by_shape,"Held shape not admitted by the label-free histogram")
        by_shape[b].append(row)
    for info in meta["width_buckets"]:
        group=by_shape[info["ceiling"]]
        require(len(group)==info["rows"] and max(map(lambda row:len(row["target"]),group))==info["max_target_tokens"],
                "Measured held rows do not match preflight shape accounting")
    return by_shape


