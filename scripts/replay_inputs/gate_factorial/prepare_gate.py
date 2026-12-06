"""Build the fixed crossed-gate evaluation roster without opening predictions."""
import argparse
import json
from pathlib import Path
import re
from shutil import copyfile

import numpy as np
from tokenizers import Tokenizer

from materialize import book, digest, pack, window_digests
from modern import paragraphs
from prepare import TOKENIZER, sha, tokenize, write

PROTOCOL="483f68241a7e1ba4ce744745269dfa3bc7ef0220528160cb675c8ec66f253c6b"
JOINT="4f4451856ad4d1827ec9e0b77c7a5ebb1b9a8bc166135eaeae55d4ff50317260"
CROSS="7b904e785d8820362198e9c317d7126be30ccccd0ac99c2ead57dd4be9d619bb"
BOOKS={"verne":("1268",r"(?m)^Chapter 1$"),"dumas":("1184",r"(?m)^Chapter 1\. Marseilles—The Arrival$")}


def build(root,joint,cross,tokenizer,opened,additional,prior_folders):
    if (sha(root/"PROTOCOL.md")!=PROTOCOL or sha(tokenizer)!=TOKENIZER
            or sha(joint/"fit-source.json")!=JOINT or sha(cross/"lock.json")!=CROSS):
        raise ValueError("protocol, comparator, or tokenizer changed")
    locks=json.loads((cross/"lock.json").read_text())["seals"]
    if any(sha(joint/f"seed-{s}/seal.json")!=digest_ for s,digest_ in locks.items()):
        raise ValueError("changed frozen neural checkpoints")
    tok=Tokenizer.from_file(str(tokenizer))
    old=json.loads(opened.read_text())
    new=json.loads(additional.read_text())
    roles={**old["train"],**new["economics"],**new["philosophy"]}
    seen=window_digests({name:tokenize(tok,text) for name,text in roles.items()})
    receipt_list={}
    for folder in [joint,cross,*prior_folders]:
        receipt=folder/("held-source.json" if folder==joint else "source-receipt.json")
        data=json.loads(receipt.read_text())
        receipt_list[folder.name]=sha(receipt)
        for key,entry in (data.get("domains") or data["sources"]).items():
            path=folder/f"{key}.npz"
            if sha(path)!=entry["sha256"]:
                raise ValueError(f"changed earlier tape: {path}")
            with np.load(path) as f:
                seen.update(digest(row.astype(np.int32,copy=False)) for row in f["windows"])
    raw=root/"raw"
    calendar=raw/"calendar.htm"
    meetings=sorted(set(re.findall(r"fomcminutes2021\d{4}\.htm",calendar.read_text())))
    if len(meetings)!=8:
        raise ValueError("2021 regular meeting roster changed")
    docs={name:tokenize(tok,"\n".join(paragraphs(raw/name))) for name in meetings}
    domains={"fomc":{**pack(root,"fomc",docs,24,seen),
                     "raw":{name:sha(raw/name) for name in meetings}}}
    seen.update(window_digests(docs))
    for label,(ident,pattern) in BOOKS.items():
        path=raw/f"{ident}.txt"
        docs=book(path,pattern,tok)
        domains[label]={**pack(root,label,docs,8,seen),"raw":{path.name:sha(path)}}
        seen.update(window_digests(docs))
    dev=json.loads((joint/"fit-source.json").read_text())["domains"]["dev"]
    if sha(joint/"dev.npz")!=dev["sha256"]:
        raise ValueError("opened development tape changed")
    copyfile(joint/"dev.npz",root/"dev.npz")
    domains["dev"]=dev
    write(root/"source-receipt.json",{"domains":domains,"calendar_sha256":sha(calendar),
                                     "previous_tape_sha256":receipt_list,"opened_input_hashes":[sha(opened),sha(additional)]})
    write(root/"lock.json",{"source":sha(root/"source-receipt.json"),"protocol":PROTOCOL,"seals":locks,
                           "joint_fit_source":JOINT,"original_cross":CROSS})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("root","joint","cross","tokenizer","opened","additional"):
        p.add_argument(field,type=Path)
    p.add_argument("prior_folders",nargs="+",type=Path)
    a=p.parse_args()
    build(a.root,a.joint,a.cross,a.tokenizer,a.opened,a.additional,a.prior_folders)
