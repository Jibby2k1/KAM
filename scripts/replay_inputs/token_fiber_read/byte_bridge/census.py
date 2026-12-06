"""Count label support and duplicate directions on the sealed WikiText byte tape."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from byte_bank import candidates


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def census(rows):
    info={width:np.zeros(5,dtype=np.int64) for width in (12,24)}
    by_age={width:np.zeros((4,3),dtype=np.int64) for width in (12,24)}
    for start in range(0,len(rows),32):
        seq=torch.from_numpy(rows[start:start+32].astype(np.int64))
        val,age,depth=candidates(seq[:,:-1])
        y=seq[:,1:,None]
        for w in info:
            v=val[:,:,:w]
            allowed=depth[:,:,:w]>0
            a=(y==v)&allowed
            hits=a.sum(2)
            group=(v[:,:,:,None]==v[:,:,None,:])&allowed[:,:,:,None]&allowed[:,:,None,:]
            first=allowed&~torch.tril(group,diagonal=-1).any(3)
            record=allowed.sum(2)
            support=record>0
            visible=first.sum(2)
            info[w]+=np.array([hits.numel(),support.sum(),(hits>0).sum(),
                              torch.clamp_min(record-1,0).sum(),(record-visible).sum()],dtype=np.int64)
            for bin_i in range(4):
                sl=slice(32*bin_i,32*(bin_i+1))
                by_age[w][bin_i]+=np.array([hits[:,sl].numel(),(hits[:,sl]>0).sum(),
                                            (a[:,sl]&(age[:,sl,:w]>=32)).any(2).sum()],dtype=np.int64)
    return {str(w):dict(totals=dict(zip(("targets","nonempty","supported","shift_removed_rank","duplicate_nullity"),
                                       info[w].tolist())),position_bins=by_age[w].tolist()) for w in info}


def run(tape,out):
    receipt=tape/"tape.safe.json"
    meta=json.loads(receipt.read_text())
    reports={}
    for role,cap in (("train",2048),("validation",512)):
        path=tape/f"{role}-bytes.npy"
        assert sha(path)==meta[role]["byte_array_sha256"]
        all_rows=np.load(path,mmap_mode="r",allow_pickle=False)
        assert all_rows.dtype==np.uint8 and all_rows.shape==(meta[role]["windows"],129)
        take=np.sort(np.random.default_rng(719665).choice(len(all_rows),cap,replace=False))
        reports[role]=census(all_rows[take])
    out.write_text(json.dumps(dict(tape=sha(receipt),panels=reports),indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.tape,a.out)
