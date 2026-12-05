"""Reconstruct the ordered whole-article TimeQA roster from the source files."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

from source_windows import FILES, digest, observations, pair_row, possibilities


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def reconstruct(source, hashes):
    selected=set(hashes)
    rows={}
    for item in json.loads(source.read_text()):
        for old,new in itertools.pairwise(sorted(observations(item))):
            if old[1]>=new[0]:
                continue
            audit=possibilities(item,old,new)
            if audit is None:
                continue
            row=pair_row(item,(old,new),audit[1] and audit[3])
            row_hash=hashlib.sha256(pack(row)).hexdigest()
            if row_hash in selected:
                rows[row_hash]=row
    return [rows[h] for h in hashes]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("lock",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    lock=json.loads(a.lock.read_text())
    if digest(a.source/"relations.json")!=lock["relations_sha256"]:
        raise ValueError("unexpected question template digest")
    roster={}
    for split,hashes in lock["selected"].items():
        filename=a.source/f"annotated_{split}.json"
        if digest(filename)!=FILES[split]:
            raise ValueError("unexpected annotation digest")
        roster[split]=reconstruct(filename,hashes)
    payload=pack(roster)+b"\n"
    if hashlib.sha256(payload).hexdigest()!=lock["roster_sha256"]:
        raise ValueError("reconstructed roster digest mismatch")
    a.output.write_bytes(payload)
