"""Causal byte-order baseline trained on the identical prediction labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from count_model import lookup
from native_tape import TARGETS, sha, write

MAX_ORDER = 7
STRENGTH = (1., 4., 16., 64.)


def raw(tape, role):
    spec=json.loads((tape/"receipt.json").read_text())["roles"][role]
    path=tape/f"{role}.npz"
    assert spec["sha256"]==sha(path)
    with np.load(path,allow_pickle=False) as a:
        return a["raw"][:,-TARGETS-MAX_ORDER:],a["docs"]


def codes(x):
    z=x[:,-TARGETS:].astype(np.uint64)
    yield z
    for i in range(1,MAX_ORDER+1):
        older=x[:,MAX_ORDER-i:MAX_ORDER-i+TARGETS].astype(np.uint64)
        z=z|(older<<np.uint64(8*i))
        yield z


def train(x):
    sequence=codes(x)
    prior=np.bincount(next(sequence).ravel().astype(np.int32),minlength=256)+.5
    tables=[]
    for z in sequence:
        keys,counts=np.unique(z,return_counts=True)
        parents,starts=np.unique(keys>>np.uint64(8),return_index=True)
        tables.append((keys,counts,parents,np.add.reduceat(counts,starts)))
    return prior/prior.sum(),tables


def losses(model,x,strength,limit=MAX_ORDER):
    prior,tables=model
    stream=codes(x)
    p=prior[next(stream)]
    yield -np.log(p)
    for keys,num,parents,den in tables[:limit]:
        z=next(stream)
        obs=lookup(keys,num,z)
        total=lookup(parents,den,z>>np.uint64(8))
        assert (obs<=total).all()
        p=(obs+strength*p)/(total+strength)
        yield -np.log(p)


def fit(tape,out):
    x,_=raw(tape,"train")
    valid,_=raw(tape,"validation")
    model=train(x)
    val=[[float(np.mean(z)) for z in losses(model,valid,strength)] for strength in STRENGTH]
    smoothing,order=np.unravel_index(np.argmin(val),np.shape(val))
    write(out,dict(tape=sha(tape/"receipt.json"),dev=val,order=int(order),strength=STRENGTH[smoothing],
                   choices=STRENGTH,targets=x.shape[0]*TARGETS))


def held(tape,selection,qualification,out):
    chosen=json.loads(selection.read_text())
    sealed=json.loads(qualification.read_text())
    assert chosen["tape"]==sealed["tape"]==sha(tape/"receipt.json")
    x,_=raw(tape,"train")
    test,g=raw(tape,"test")
    model=train(x)
    final=list(losses(model,test,chosen["strength"],chosen["order"]))[-1]
    groups={str(int(k)):[int(final[g==k].size),float(final[g==k].sum())] for k in np.unique(g)}
    write(out,dict(tape=sealed["tape"],qualification=sha(qualification),selection=sha(selection),groups=groups,
                   nll=float(final.mean()),order=chosen["order"],strength=chosen["strength"]))


def fixture():
    a=np.tile(np.arange(MAX_ORDER+TARGETS,dtype=np.uint8),(30,1))
    model=train(a)
    one=list(losses(model,a,1.,1))
    assert one[1].mean()<one[0].mean()
    keys,counts,parents,den=model[1][0]
    assert (keys[0], counts[0], parents[0], den[0])==(6*256+7,30,6,30)
    # The 72-bit eighth-order key cannot fit into uint64 with a byte label.
    # MAX_ORDER is frozen at seven, the largest lossless packed key.
    assert MAX_ORDER==7
    print("Count pack, context totals and predictive backoff verified")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fixture","fit","held"))
    p.add_argument("tape",type=Path,nargs="?")
    p.add_argument("run",type=Path,nargs="?")
    a=p.parse_args()
    if a.stage=="fixture":
        fixture()
    elif a.stage=="fit":
        fit(a.tape,a.run/"count-fit.json")
    else:
        held(a.tape,a.run/"count-fit.json",a.run/"QUALIFIED.json",a.run/"count-test.json")
