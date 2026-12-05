"""Aggregate availability of exact older-word cues in the fixed native training tape."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

WORD = re.compile(rb"[A-Za-z]+")


def count(data):
    target=Counter()
    for row in data:
        visible=Counter()
        markers={}
        b=row.tobytes()
        for mark in WORD.finditer(b):
            s,e=mark.span()
            if not s or e==len(b):
                continue
            word=mark[0].lower()
            present=visible[word]
            prior=markers.get(word)
            if 5<=len(word)<=12 and s>=32 and present==1:
                first,last=prior
                distance=s-first
                if 16<=distance<=112 and last<=s-17:
                    band="16-31" if distance<32 else ("32-63" if distance<64 else "64-112")
                    target.update({"starts":1,"bytes":len(word),f"starts_{band}":1})
            visible[word]+=1
            markers[word]=(s,e)
    return dict(target)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    rec=(a.tape/"tape.safe.json").read_bytes()
    info=json.loads(rec)["train"]
    path=a.tape/"train-bytes.npy"
    assert sha256(path.read_bytes()).hexdigest()==info["byte_array_sha256"]
    data=np.load(path,allow_pickle=False)
    local=count(data)
    assert sum(local[k] for k in local if k.startswith("starts_"))==local["starts"]
    out={"tape_sha256":sha256(rec).hexdigest(),"training_targets":info["targets"],"lexical_proxy":local}
    a.output.write_text(json.dumps(out,sort_keys=True,allow_nan=False)+"\n")
