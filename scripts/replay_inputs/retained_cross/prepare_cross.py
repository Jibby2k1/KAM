"""Prepare intact held text and seal inherited fits without inspecting their predictions."""
import argparse
import json
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np
from tokenizers import Tokenizer

from materialize import book, digest, pack, window_digests
from prepare import TOKENIZER, sha, tokenize, write

PROTOCOL="bab11825d2367123bd9d30cd31130011ba5299a1f9061372b7832adcb497ab1c"
CANADA="f0533ecb31eb9a0679b60804c824858aa67c2d0a237492f47007d1d6296e2b62"
PILOT="5cc16145e55fba15d3d83b9441575aa9ec1801459549c090ba1059f61922f19b"
SEALS={
    "881431":"5669b9c75f1713809385f784e2e296b1af3424c01062b627a22aacae47abbc1f",
    "881449":"676f4fdc1e7828d1c53d3dba24f7927742789af5ae8b3167c88eaf20d983ae20",
    "881461":"58959e88eed84eb514f5481f091c20bcb12d743a409f43e55d93e41618b3c26c",
}
BOOKS={"shelley":("84",r"(?m)^Letter 1$"),"london":("215",r"(?m)^Chapter I\. Into the Primitive$"),
       "dickens":("1023",r"(?m)^CHAPTER I$")}


def canadian_document(path):
    dom=BeautifulSoup(path.read_bytes(),"html.parser")
    main=dom.select_one("main#main-content")
    blocks=main.select(".cfct-widget-module-bochtml .cfct-mod-content")
    lines=[" ".join(n.get_text(" ",strip=True).split())
           for block in blocks for n in block.find_all(("p","li","h2","h3"))
           if n.get_text(strip=True) and not n.find_parent("li")]
    if len(lines)<25 or not lines[0].startswith("This is an account of the deliberations"):
        raise ValueError(f"unexpected article extraction at {path.name}")
    return "\n".join(lines)


def prepare_cross(root, joint, tokenizer, opened, additional, previous_folders):
    if (sha(root/"PROTOCOL.md")!=PROTOCOL or sha(root/"canada-urls.txt")!=CANADA
            or sha(tokenizer)!=TOKENIZER or sha(joint/"backoff-dev.json")!=PILOT):
        raise ValueError("changed frozen input")
    if any(sha(joint/f"seed-{seed}/seal.json")!=h for seed,h in SEALS.items()):
        raise ValueError("changed source fit seals")
    tok=Tokenizer.from_file(str(tokenizer))
    original=json.loads(opened.read_text())
    add=json.loads(additional.read_text())
    roles={**original["train"],**add["economics"],**add["philosophy"]}
    seen=window_digests({name:tokenize(tok,text) for name,text in roles.items()})
    prior={}
    for folder in [joint,*previous_folders]:
        receipt_file=folder/("held-source.json" if folder==joint else "source-receipt.json")
        receipt=json.loads(receipt_file.read_text())
        meta=receipt["domains"] if folder==joint else receipt["sources"]
        prior[folder.name]=sha(receipt_file)
        for name,record in meta.items():
            path=folder/f"{name}.npz"
            if sha(path)!=record["sha256"]:
                raise ValueError(f"changed prior tape: {path}")
            with np.load(path) as f:
                seen.update(digest(row.astype(np.int32,copy=False)) for row in f["windows"])
    raw=root/"raw"
    links=dict(line.split() for line in (root/"canada-urls.txt").read_text().splitlines())
    if len(links)!=8:
        raise ValueError("incorrect announcement roster")
    meetings={date:tokenize(tok,canadian_document(raw/f"{date}.html")) for date in links}
    domains={"canada":{**pack(root,"canada",meetings,24,seen),
                       "raw":{date:{"url":url,"sha256":sha(raw/f"{date}.html")} for date,url in links.items()}}}
    seen.update(window_digests(meetings))
    for name,(number,rule) in BOOKS.items():
        path=raw/f"{number}.txt"
        docs=book(path,rule,tok)
        domains[name]={**pack(root,name,docs,8,seen),"raw":{path.name:sha(path)}}
        seen.update(window_digests(docs))
    write(root/"source-receipt.json",{"domains":domains,"original":[sha(opened),sha(additional)],
                                     "prior_exact_window_receipts":prior})
    write(root/"lock.json",{"protocol":PROTOCOL,"canada_roster":CANADA,"source":sha(root/"source-receipt.json"),
                           "seals":SEALS,"opened_pilot":PILOT,"independent_fraction":1/32})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","joint","tokenizer","opened","additional"):
        p.add_argument(name,type=Path)
    p.add_argument("previous_folders",nargs="+",type=Path)
    a=p.parse_args()
    prepare_cross(a.root,a.joint,a.tokenizer,a.opened,a.additional,a.previous_folders)
