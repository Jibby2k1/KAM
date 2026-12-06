"""Strictly causal longest-suffix cache candidates for the subword tape."""
import argparse
import json
from pathlib import Path

import numpy as np

from prepare import WINDOW, TARGETS, sha_file

DEPTHS=(8,4,2,1)
NEAR=16
FAR=8
HORIZON=128


def address(tokens):
    slots=np.zeros((TARGETS, NEAR+FAR,2),dtype=np.int16)
    history={k:{} for k in DEPTHS}
    seq=tokens.tolist()
    for t in range(len(seq)):
        keys={k:tuple(seq[t-k:t]) for k in DEPTHS if t>=k}
        if t>=WINDOW-TARGETS:
            rows=slots[t-(WINDOW-TARGETS)]
            used=set()
            near=far=0
            for depth,key in keys.items():
                previous=history[depth].get(key,())
                for loc in reversed(previous):
                    if loc in used:
                        continue
                    elapsed=t-loc
                    if elapsed<=HORIZON:
                        if near==NEAR:
                            continue
                        j=near
                        near+=1
                    else:
                        if far==FAR:
                            if near==NEAR:
                                break
                            continue
                        j=NEAR+far
                        far+=1
                    rows[j]=loc,depth
                    used.add(loc)
                if near==NEAR and far==FAR:
                    break
        for depth,key in keys.items():
            history[depth].setdefault(key,[]).append(t)
    return slots


def build(tape,out):
    receipt=json.loads((tape/"receipt.json").read_text())
    out.mkdir(mode=0o700,exist_ok=False)
    rows={}
    t=np.arange(WINDOW-TARGETS,WINDOW)[:,None]
    for key,a in receipt["roles"].items():
        path=tape/f"{key}.npz"
        assert sha_file(path)==a["sha256"]
        with np.load(path,allow_pickle=False) as data:
            bank=np.stack([address(row) for row in data["tokens"]])
        pos,depth=np.moveaxis(bank,-1,0)
        assert np.all((depth==0)|(pos<t))
        assert np.all((depth[:,:,:NEAR]==0)|((t-pos)[:,:,:NEAR]<=HORIZON))
        assert np.all((depth[:,:,NEAR:]==0)|((t-pos)[:,:,NEAR:]>HORIZON))
        p=out/f"{key}.npy"
        np.save(p,bank,allow_pickle=False)
        rows[key]=dict(hash=sha_file(p),shape=list(bank.shape),
                       active=float(np.mean(np.any(depth>0,axis=-1))),
                       far=float(np.mean(np.any(depth[:,:,NEAR:]>0,axis=-1))))
    stamp=dict(tape=sha_file(tape/"receipt.json"),roles=rows)
    (out/"receipt.json").write_text(json.dumps(stamp,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("tape",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    build(a.tape,a.out)
