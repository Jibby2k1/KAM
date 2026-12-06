"""Fit a dev-selected count control on exactly the paired byte training windows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from count_model import STRENGTH, count_model, data, likelihood

SEEDS=(611479,611489,611521)
WINDOWS=512*32


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_for_seed(tape, seed):
    meta=json.loads((tape/"tape.safe.json").read_text())
    train=data(tape,"train",meta)
    order=np.random.default_rng(seed).permutation(len(train))[:WINDOWS]
    return count_model(train[order]),hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()


def run(tape,out):
    receipt=tape/"tape.safe.json"
    manifest=json.loads(receipt.read_text())
    valid=data(tape,"validation",manifest)
    chosen=np.sort(np.random.default_rng(256718).choice(len(valid),min(len(valid),768),replace=False))
    fits={}
    for seed in SEEDS:
        params,order=fit_for_seed(tape,seed)
        # Higher orders omit progressively more labels. Compare orders on
        # the same admissible suffix to choose without a changing denominator.
        full_length=valid.shape[1]-1
        val=[float(loss[:,-(full_length-5):].mean()) for loss in likelihood(params,valid[chosen].copy())]
        fits[str(seed)]=dict(selected=int(np.argmin(val)),dev=val,train_order=order,windows=WINDOWS)
    out.write_text(json.dumps(dict(fits=fits,tape=sha(receipt),smoothing=STRENGTH),indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.tape,a.out)
