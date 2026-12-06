"""Aggregate the contextual key/value factorial and frozen replacement effects."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random

ARMS=("static/static","early/static","static/early","early/early")
DRAWS=10000


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def clustered(groups, contrasts, positions):
    sizes=Counter(groups)
    ids=sorted(sizes)
    rng=random.Random(198881)
    draws=[rng.choices(ids,k=len(ids)) for _ in range(DRAWS)]
    denominators=[positions*sum(sizes[h] for h in draw) for draw in draws]
    outputs={}
    for name,window in contrasts.items():
        sums=Counter()
        for h,value in zip(groups,window):
            sums[h]+=value
        interval=sorted(sum(sums[h] for h in draw)/d for draw,d in zip(draws,denominators))
        outputs[name]=dict(gain=sum(window)/(len(groups)*positions),
                           interval=[interval[249],interval[9749]])
    return outputs


def summarize(root,receipt):
    raw=json.loads(receipt.read_text())
    assert raw["code"]==sha(root/"contextual_history_read.py")
    assert raw["protocol"]==sha(root/"CONTEXTUAL_HISTORY_READ.md")
    assert raw["training"]==65536 and raw["positions"]==16384 and raw["rank"]==32
    data=raw["results"]
    groups=raw["groups"]
    assert len(groups)==128 and len(set(groups))==113
    assert all(len(v)==128 and all(map(isfinite,v)) for row in data.values() for v in row.values())

    contrasts={}

    def difference(label,a,b):
        contrasts[label]=[x-y for x,y in zip(data[a]["loss"],data[b]["loss"])]

    for arm in ARMS:
        fit=f"{arm}/intact/0.25"
        difference(f"{arm} vs short","short",fit)
        difference(f"{arm} vs lexical","lexical",fit)
        if arm!="static/static":
            difference(f"{arm} vs static","static/static/intact/0.25",fit)
        for edit in ("wrong-key","wrong-value","wrong-both"):
            difference(f"{arm} {edit}",f"{arm}/{edit}/0.25",fit)
        keys=contrasts[f"{arm} wrong-key"]
        values=contrasts[f"{arm} wrong-value"]
        both=contrasts[f"{arm} wrong-both"]
        contrasts[f"{arm} symmetric key"]=[(k+b-v)/2 for k,v,b in zip(keys,values,both)]
        contrasts[f"{arm} symmetric value"]=[(v+b-k)/2 for k,v,b in zip(keys,values,both)]
        contrasts[f"{arm} replacement interaction"]=[b-k-v for k,v,b in zip(keys,values,both)]
    difference("contextual keys given contextual values","static/early/intact/0.25","early/early/intact/0.25")
    difference("contextual values given contextual keys","early/static/intact/0.25","early/early/intact/0.25")
    measured=clustered(groups,contrasts,128)
    passers=[]
    for arm in ARMS[1:]:
        if all(measured[f"{arm} {k}"]["interval"][0]>0
               for k in ("vs static","vs short","vs lexical","wrong-both")):
            passers.append(arm)
    energy=sum(data["oracle"]["weighted_energy"])
    heads={}
    for name,row in data.items():
        heads[name]=dict(nll=sum(row["loss"])/raw["positions"])
        if "weighted_error" in row:
            heads[name].update(weighted_error=sum(row["weighted_error"])/energy,
                               cosine=sum(row["cosine"])/raw["positions"])
    meta={k:v for k,v in raw.items() if k not in ("groups","results")}
    return dict(meta, groups=len(set(groups)),receipt_sha256=sha(receipt),draws=DRAWS,
                heads=heads,comparisons=measured,passed=passers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","receipt","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.receipt),indent=2,sort_keys=True)+"\n")
