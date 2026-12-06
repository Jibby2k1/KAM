"""Prepare the fresh factual and nonfiction roles for ablated memory training."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from materialize import book,digest,pack,window_digests
from prepare import TOKENIZER,sha,tokenize,write
from prepare_held import MONTHS,minutes

PROTOCOL="19476454b4748f8bc9dbfca8d8b9031d4fdc8445b32745a49ccf57214838db58"
BOOKS={"machiavelli":("1232",r"(?m)^CHAPTER I\.$"),"nietzsche":("4363",r"(?m)^PREFACE$")}


def build(root,tokenizer,opened,additional,prior):
    if sha(root/"PROTOCOL.md")!=PROTOCOL or sha(tokenizer)!=TOKENIZER:
        raise ValueError("registered protocol or tokenizer changed")
    tok=Tokenizer.from_file(str(tokenizer))
    old=json.loads(opened.read_text())
    add=json.loads(additional.read_text())
    roles={**old["train"],**add["economics"],**add["philosophy"]}
    seen=window_digests({name:tokenize(tok,text) for name,text in roles.items()})
    receipts={}
    for folder in prior:
        path=folder/("held-source.json" if folder.name in ("retained-joint","common-pretrained-identity") else "source-receipt.json")
        receipts[folder.name]=sha(path)
        rec=json.loads(path.read_text())
        for name,v in (rec.get("domains") or rec["sources"]).items():
            tape=folder/f"{name}.npz"
            if sha(tape)!=v["sha256"]:
                raise ValueError(f"changed prior tape {tape}")
            with np.load(tape) as data:
                seen.update(digest(row.astype(np.int32,copy=False)) for row in data["windows"])
    raw=root/"raw"
    real={month:tokenize(tok,minutes(raw/f"{month}.html")) for month in MONTHS}
    urls={month:{"url":f"https://www.bankofengland.co.uk/monetary-policy-summary-and-minutes/2024/{month}-2024",
                 "sha256":sha(raw/f"{month}.html")} for month in MONTHS}
    domains={"england":{**pack(root,"england",real,24,seen),"raw":urls}}
    seen.update(window_digests(real))
    for label,(code,boundary) in BOOKS.items():
        path=raw/f"{code}.txt"
        docs=book(path,boundary,tok)
        domains[label]={**pack(root,label,docs,8,seen),"raw":{path.name:sha(path)}}
        seen.update(window_digests(docs))
    write(root/"held-source.json",{"protocol":PROTOCOL,"domains":domains,"prior_receipts":receipts,
                                   "original_text_sha256":[sha(opened),sha(additional)]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","tokenizer","opened","additional"):
        p.add_argument(name,type=Path)
    p.add_argument("prior",nargs="+",type=Path)
    a=p.parse_args()
    build(a.root,a.tokenizer,a.opened,a.additional,a.prior)
