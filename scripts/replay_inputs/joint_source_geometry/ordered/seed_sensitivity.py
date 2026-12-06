"""Resample matched training seeds and documents together."""
import argparse
import json
from pathlib import Path

import numpy as np

from order_score import COHORTS, SEEDS, load, sha


def run(root):
    lock=sha(root/"QUALIFIED.json")
    rows={}
    for seed in SEEDS:
        for mode in ("recent","mean","control","detached"):
            blob=load(root/f"held-{seed}-{mode}.json")
            assert blob["seal"]==lock
            rows[seed,mode]=blob["scores"]
    sensitivity={}
    for cohort in COHORTS:
        baseline=rows[SEEDS[0],"recent"][cohort]
        docs=tuple(baseline["groups"])
        j=baseline["metrics"].index("loss")
        def group(mode):
            shape=[]
            for seed in SEEDS:
                d=rows[seed,mode][cohort]
                assert tuple(d["groups"])==docs
                shape.append([d["groups"][i][0] for i in docs])
            return np.asarray(shape)
        recent=group("recent")
        count=recent[...,0]
        rng=np.random.default_rng(704823)
        pairs=rng.integers(len(docs),size=(20000,len(docs)))
        boot_weights=rng.multinomial(3,np.full(3,1/3),size=len(pairs)).T
        den=(count[:,pairs].sum(2)*boot_weights).sum(0)
        assert (den>0).all()
        sensitivity[cohort]={}
        for mode in ("mean","control","detached"):
            b=group(mode)
            np.testing.assert_array_equal(b[...,0],count)
            x=b[...,j]-recent[...,j]
            values=(x[:,pairs].sum(2)*boot_weights).sum(0)/den
            sensitivity[cohort][f"recent_over_{mode}"]=dict(
                ci=np.quantile(values,[.025,.975]).tolist(),
                mean=float(x.sum()/count.sum()),
                fraction_positive=float(np.mean(values>0)))
    return dict(seal=lock,cohorts=sensitivity)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.root),indent=2,sort_keys=True)+"\n")
