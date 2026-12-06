"""Compare the fresh address-trained arm with the separate wider lexical reference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from summarize_auxiliary import SEEDS, interval, read


def summarize(path):
    digest=hashlib.sha256((path/"SEALED.json").read_bytes()).hexdigest()
    data=[]
    for a,mode in (("positive","auxiliary"),("wider_lexical","wider_reference")):
        rows=[]
        for seed in SEEDS:
            item=read(path/"scores"/mode/f"{seed}-{a}.json")
            assert (item["seed"],item["arm"],item["mode"],item["seal"])==(seed,a,mode,digest)
            rows.append(item["roles"])
        data.append(rows)
    report={}
    wide={}
    for role in ("book","fr"):
        groups=sorted(data[0][0][role])
        assert all(set(rows[role])==set(groups) for arm in data for rows in arm)
        correct,other=[np.asarray([[x[role][g] for g in groups] for x in arm]) for arm in data]
        assert np.array_equal(correct[...,[0,6]],other[...,[0,6]])
        n=correct[...,0]
        rng=np.random.default_rng(91711)
        draw=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=20000)
        seeds=rng.multinomial(3,np.full(3,1/3),size=len(draw))
        report[role]=dict(loss_gain=interval(other[...,1]-correct[...,1],n,draw,seeds),
            eligible_gain=interval(correct[...,7]-other[...,7],correct[...,6],draw,seeds))
        t=other.sum((0,1))
        wide[role]=dict(ppl=float(np.exp(t[1]/t[0])),nll=t[1]/t[0],eligible_recovery=t[7]/t[6],
                        cropped=t[2]/t[0],coverage=t[5]/t[0])
    return dict(seal=digest,reference=wide,comparisons=report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.receipts),indent=2,sort_keys=True,allow_nan=False)+"\n")
