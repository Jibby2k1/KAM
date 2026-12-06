"""Same-exposure smoothed subword counts and frozen held evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np

from prepare import TARGETS, WINDOW, sha_file

DEPTH=4
SMOOTH=(1.,4.,16.,64.,256.)


def read(path):
    return json.loads(path.read_text())


def tokens(tape,role):
    p=tape/f"{role}.npz"
    r=read(tape/"receipt.json")
    assert sha_file(p)==r["roles"][role]["sha256"]
    with np.load(p,allow_pickle=False) as x:
        return x["tokens"],x["hosts"]


def packed(rows,k):
    views=np.lib.stride_tricks.sliding_window_view(rows,k,axis=1)
    return np.ascontiguousarray(views[:,WINDOW-TARGETS-k+1:WINDOW-k+1])


def codes(a):
    a=np.ascontiguousarray(a,dtype="<u2")
    return a.view(np.dtype((np.void,a.shape[-1]*2))).reshape(-1)


def search(keys,count,query):
    i=np.minimum(np.searchsorted(keys,query),len(keys)-1)
    return np.where(keys[i]==query,count[i],0)


def train(rows):
    prior=np.bincount(rows[:,-TARGETS:].reshape(-1),minlength=50257)+.5
    tables=[]
    for depth in range(1,DEPTH+1):
        a=packed(rows,depth+1)
        history=np.unique(codes(a[:,:,:-1]),return_counts=True)
        emission=np.unique(codes(a),return_counts=True)
        tables.append((history,emission))
    return prior/prior.sum(),tables


def evaluate(model,rows):
    unigram,tables=model
    target=rows[:,-TARGETS:].ravel()
    a=[]
    for depth,(hist,em) in enumerate(tables,1):
        x=packed(rows,depth+1)
        a.append((search(*hist,codes(x[:,:,:-1])),search(*em,codes(x))))
    return unigram[target],a


def losses(z,strength):
    p,v=z
    yield -np.log(p)
    for n,y in v:
        p=(y+strength*p)/(n+strength)
        yield -np.log(p)


def metrics(nll,raw,ids,weights):
    a,b=np.unique(ids,return_inverse=True)
    i=np.repeat(b,TARGETS)
    count=np.bincount(i)
    by=weights[raw[:,-TARGETS:].ravel()]
    data=np.column_stack([count,np.bincount(i,weights=by),np.bincount(i,weights=nll)])
    return dict(columns=["targets","bytes","nll"],groups={k:v.tolist() for k,v in zip(a,data,strict=True)},
                nll=float(nll.mean()),bits_per_byte=float(nll.sum()/by.sum()/np.log(2)))


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")


def main(root,phase):
    tape=root/"tape"
    shelf=root/"count"
    shelf.mkdir(mode=0o700,exist_ok=True)
    fit=shelf/"SEAL.json"
    stamp=sha_file(tape/"receipt.json")
    rows,_=tokens(tape,"train")
    model=train(rows)
    if phase=="fit":
        validate,_=tokens(tape,"validation")
        entries=evaluate(model,validate)
        grid=[[float(x.mean()) for x in losses(entries,z)] for z in SMOOTH]
        i,j=np.unravel_index(np.argmin(grid),np.shape(grid))
        assert not fit.exists()
        write(fit,dict(tape=stamp,depth=int(j),strength=SMOOTH[i],calibration=grid))
        return
    spec=read(fit)
    assert spec["tape"]==stamp
    special=read(root/"tokenizer.json")["model"]["vocab"]
    weights=np.zeros(50257,dtype=np.int32)
    for k,v in special.items():
        weights[v]=len(k)
    tasks=[("native",tape,"test"),("book",root/"transfer_tape","book"),("fr",root/"transfer_tape","fr")]
    result={}
    for name,folder,role in tasks:
        x,d= tokens(folder,role)
        nll=list(losses(evaluate(model,x),spec["strength"]))[spec["depth"]]
        result[name]=metrics(nll,x,d,weights)
    write(shelf/"result.json",dict(fit=sha_file(fit),test=stamp,
          transfer=sha_file(root/"transfer_tape"/"receipt.json"),reports=result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("fit","test"))
    a=p.parse_args()
    main(a.root,a.phase)
