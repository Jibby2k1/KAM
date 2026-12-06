"""Build the new held roles without exposing predictions to training."""
import argparse
import json
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np
from tokenizers import Tokenizer

from materialize import book,digest,pack,window_digests
from prepare import TOKENIZER,sha,tokenize,write

PROTOCOL="c5dde70b2de0717c9740d6c6300f0dc5eb958df25238cb2b0e2a02877673cf05"
MONTHS=("february","march","may","june","august","september","november","december")
BOOKS={"vanloon":("754",r"(?m)^HIGH Up in the North in the land called Svithjod"),"washington":("2376",r"(?m)^Chapter I\.$")}


def minutes(path):
    page=BeautifulSoup(path.read_bytes(),"html.parser")
    heads=[h for h in page.find_all(("h2","h3")) if h.get_text(" ",strip=True).startswith("Minutes of the Monetary Policy Committee")]
    if len(heads)!=1:
        raise ValueError(f"missing 2025 minutes heading in {path.name}")
    page_content=heads[0].find_parent(class_="page-content")
    for element in page_content.select("script, style, sup"):
        element.decompose()
    nodes=page_content.find_all(("p","li","h2","h3","h4"))
    offset=next(i for i,x in enumerate(nodes) if x is heads[0])
    lines=[]
    for node in nodes[offset:]:
        text=" ".join(node.get_text(" ",strip=True).split())
        if text.startswith("Monetary Policy Committee voting history"):
            break
        if text and not node.find_parent("li"):
            lines.append(text)
    if len(lines)<33 or not any("Treasury representative" in s for s in lines):
        raise ValueError(f"incomplete formal minutes in {path.name}")
    return "\n".join(lines)


def build(root,tokenizer,opened,additional,prior):
    if sha(root/"PROTOCOL.md")!=PROTOCOL or sha(tokenizer)!=TOKENIZER:
        raise ValueError("protocol or tokenizer changed")
    tok=Tokenizer.from_file(str(tokenizer))
    old=json.loads(opened.read_text())
    add=json.loads(additional.read_text())
    roles={**old["train"],**add["economics"],**add["philosophy"]}
    seen=window_digests({name:tokenize(tok,text) for name,text in roles.items()})
    receipts={}
    for folder in prior:
        path=folder/("held-source.json" if folder.name=="retained-joint" else "source-receipt.json")
        receipts[folder.name]=sha(path)
        receipt=json.loads(path.read_text())
        for name,d in (receipt.get("domains") or receipt["sources"]).items():
            tape=folder/f"{name}.npz"
            if sha(tape)!=d["sha256"]:
                raise ValueError(f"prior tape changed: {tape}")
            with np.load(tape) as data:
                seen.update(digest(row.astype(np.int32,copy=False)) for row in data["windows"])
    raw=root/"raw"
    texts={month:tokenize(tok,minutes(raw/f"{month}.html")) for month in MONTHS}
    england={month:{"url":f"https://www.bankofengland.co.uk/monetary-policy-summary-and-minutes/2025/{month}-2025",
                    "sha256":sha(raw/f"{month}.html")} for month in MONTHS}
    domains={"england":{**pack(root,"england",texts,24,seen),"raw":england}}
    seen.update(window_digests(texts))
    for label,(number,pat) in BOOKS.items():
        path=raw/f"{number}.txt"
        articles=book(path,pat,tok)
        domains[label]={**pack(root,label,articles,8,seen),"raw":{path.name:sha(path)}}
        seen.update(window_digests(articles))
    write(root/"held-source.json",{"protocol":PROTOCOL,"domains":domains,"prior_receipts":receipts,
                                   "original_text_sha256":[sha(opened),sha(additional)]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","tokenizer","opened","additional"):
        p.add_argument(name,type=Path)
    p.add_argument("prior",nargs="+",type=Path)
    a=p.parse_args()
    build(a.root,a.tokenizer,a.opened,a.additional,a.prior)
