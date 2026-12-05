"""Reconstruct the fixed published roster from original TimeQA annotations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from source import FILES, construct, digest


def pack(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":")).encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("lock",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    lock=json.loads(args.lock.read_text())
    if digest(args.input/"relations.json") != lock["relations_sha256"]:
        raise ValueError("unexpected relation templates")
    result={}
    for split, hashes in lock["selected"].items():
        source=args.input/f"annotated_{split}.json"
        if digest(source)!=FILES[split]:
            raise ValueError(f"unexpected annotation digest for {split}")
        eligible={}
        selected=set(hashes)
        for sample in json.loads(source.read_text()):
            for row in construct(sample,Counter()):
                h=hashlib.sha256(pack(row)).hexdigest()
                if h in selected:
                    eligible[h]=row
        result[split]=[eligible[h] for h in hashes]
    roster=pack(result)+b"\n"
    if hashlib.sha256(roster).hexdigest()!=lock["roster_sha256"]:
        raise ValueError("published roster digest mismatch")
    args.output.write_bytes(roster)


if __name__=="__main__":
    main()
