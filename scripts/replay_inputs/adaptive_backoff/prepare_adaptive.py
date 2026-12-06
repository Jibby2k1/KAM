"""Construct source-disjoint adaptive memory evaluation tapes."""
import argparse
import json
from pathlib import Path
import re
from shutil import copyfile

import numpy as np
from tokenizers import Tokenizer

from materialize import book,digest,pack,window_digests
from modern import paragraphs
from prepare import TOKENIZER,sha,tokenize,write

PROTOCOL="2aec973e20506876440550e0f4ca98fe0681800b1b5afd5f03bf251d98f27881"
PRIOR="e529201344eff55711d8d2c5a5912e578efa5d6ee6d5b712e8e8fb8f41bb08ac"
BOOKS={"bronte":("768",r"(?m)^CHAPTER I$"),"wells":("36",r"(?m)^BOOK ONE$")}


def build(root,gate,tokenizer,opened,additional,prior):
    if sha(root/"PROTOCOL.md")!=PROTOCOL or sha(gate/"lock.json")!=PRIOR or sha(tokenizer)!=TOKENIZER:
        raise ValueError("registered preparation input changed")
    tok=Tokenizer.from_file(str(tokenizer))
    o=json.loads(opened.read_text())
    a=json.loads(additional.read_text())
    seen=window_digests({k:tokenize(tok,v) for k,v in {**o["train"],**a["economics"],**a["philosophy"]}.items()})
    prior_hashes={}
    for folder in [gate,*prior]:
        path=folder/("held-source.json" if folder.name=="retained-joint" else "source-receipt.json")
        prior_hashes[folder.name]=sha(path)
        receipt=json.loads(path.read_text())
        for name,e in (receipt.get("domains") or receipt["sources"]).items():
            tape=folder/f"{name}.npz"
            if sha(tape)!=e["sha256"]:
                raise ValueError(f"prior tape changed {tape}")
            with np.load(tape) as f:
                seen.update(digest(row.astype(np.int32,copy=False)) for row in f["windows"])
    raw=root/"raw"
    calendar=raw/"calendar.htm"
    meetings=sorted(set(re.findall(r"fomcminutes2026\d{4}\.htm",calendar.read_text())))
    if len(meetings)!=7 or meetings[-1]!="fomcminutes20261028.htm":
        raise ValueError("registered 2026 meeting roster changed")
    docs={name:tokenize(tok,"\n".join(paragraphs(raw/name))) for name in meetings}
    domains={"fomc":{**pack(root,"fomc",docs,24,seen),"raw":{name:sha(raw/name) for name in meetings}}}
    seen.update(window_digests(docs))
    for name,(number,pat) in BOOKS.items():
        path=raw/f"{number}.txt"
        docs=book(path,pat,tok)
        domains[name]={**pack(root,name,docs,8,seen),"raw":{path.name:sha(path)}}
        seen.update(window_digests(docs))
    origin=gate/"source-receipt.json"
    ref=json.loads(origin.read_text())["domains"]["dev"]
    copyfile(gate/"dev.npz",root/"dev.npz")
    if sha(root/"dev.npz")!=ref["sha256"]:
        raise ValueError("opened fitting input changed")
    source={"domains":{"dev":ref,**domains},"previous":prior_hashes,
            "open_documents":[sha(opened),sha(additional)],"calendar_sha256":sha(calendar)}
    write(root/"source-receipt.json",source)
    write(root/"lock.json",{"source":sha(root/"source-receipt.json"),"protocol":PROTOCOL,"previous_lock":PRIOR})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","gate","tokenizer","opened","additional"):
        p.add_argument(name,type=Path)
    p.add_argument("prior",nargs="+",type=Path)
    a=p.parse_args()
    build(a.root,a.gate,a.tokenizer,a.opened,a.additional,a.prior)
