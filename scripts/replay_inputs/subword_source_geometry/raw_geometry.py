"""Matched-label neighborhood evidence using only raw prefix token histograms."""
import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from geometry import sample
from prepare import sha_file
from train import inputs, read, write


def raw_cosine(contexts):
    histories=[Counter(x) for x in contexts.reshape(-1,contexts.shape[-1]).tolist()]
    norms=np.sqrt([sum(v*v for v in bag.values()) for bag in histories])
    count=len(histories)
    dot=np.eye(count,dtype=np.float64)
    for i,j in itertools.combinations(range(count),2):
        a,b=histories[i],histories[j]
        dot[i,j]=dot[j,i]=sum(v*b.get(k,0) for k,v in a.items())/(norms[i]*norms[j])
    return dot


def evaluate(root):
    seal=root/"run"/"SEALED.json"
    assert read(seal)["tape"]==sha_file(root/"tape"/"receipt.json")
    fixed=inputs(root/"tape",root/"bank","test",torch.device("cpu"))
    values,prefix=sample(*fixed)
    distances=raw_cosine(prefix)
    emitted=values.ravel()
    pair=np.repeat(np.arange(len(values)),2)
    labels=np.tile([1,0],len(values))
    allowed=(emitted[:,None]==emitted[None,:])&(pair[:,None]!=pair[None,:])
    use=allowed.any(1)
    near=np.where(allowed,distances,-np.inf).argmax(1)[use]
    rng=np.random.default_rng(220057)
    perms=labels[None,:]^np.repeat(rng.integers(0,2,size=(400,len(values)),dtype=np.int8),2,axis=1)
    stat=(labels[use]==labels[near]).mean()
    null=(perms[:,use]==perms[:,near]).mean(1)
    rows=dict(count_neighbor=float(stat),bootstrap_label_null=np.quantile(null,[.025,.975]).tolist(),
              eligible=int(use.sum()),pairs=len(values),seal=sha_file(seal))
    write(root/"run"/"raw-geometry.json",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    evaluate(a.root)
