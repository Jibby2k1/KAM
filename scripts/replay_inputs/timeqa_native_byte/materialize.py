"""Recover the exact ordered released text from pinned TimeQA article files."""
import argparse
import hashlib
from html import unescape
import json
from pathlib import Path
import unicodedata
from urllib.parse import unquote


def title(path):
    spelling=unescape(unquote(path.split("/wiki/",1)[-1]))
    return " ".join(unicodedata.normalize("NFKC",spelling).casefold().replace("_"," ").split())


def pack(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":")).encode()


def recover(path,keys):
    allowed=set(keys)
    found={}
    for item in json.loads(path.read_text()):
        tag=title(item["link"])
        text="\n".join(item["paras"])
        signature=hashlib.sha256(pack([tag,text])).hexdigest()
        if signature in allowed:
            found[signature]=(tag,text)
    return dict(found[h] for h in keys)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("lock",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    fixed=json.loads(a.lock.read_text())
    documents={}
    for split,seal in fixed["split"].items():
        path=a.source/seal["source"]
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=seal["source_sha256"]:
                raise ValueError("source digest mismatch")
        documents[split]=recover(path,seal["selected_documents"])
    payload=pack(documents)+b"\n"
    if hashlib.sha256(payload).hexdigest()!=fixed["document_tape_sha256"]:
        raise ValueError("document tape digest mismatch")
    a.output.write_bytes(payload)
