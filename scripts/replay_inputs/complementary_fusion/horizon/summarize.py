"""Pair the fixed-horizon scores by target, source issue and training seed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HORIZONS=(1024,4096,8192)


def read(p):
    return json.loads(p.read_text())


def summarize(folder):
    r=[read(folder/f"{w}.json") for w in HORIZONS]
    assert [x["width"] for x in r]==list(HORIZONS)
    assert len({(x["nested"],x["target_identity"],x["pretrained_seal"],x["targets"]) for x in r})==1
    seeds=sorted(r[0]["seeds"])
    groups=sorted(r[0]["seeds"][seeds[0]])
    assert len(seeds)==3 and len(groups)==8
    columns=r[0]["columns"]
    data={}
    frozen_arrays=[folder/f"{w}-cropped.npy" for w in HORIZONS]
    first=np.load(frozen_arrays[0],allow_pickle=False)
    for one,p in zip(r,frozen_arrays,strict=True):
        assert one["columns"]==columns and set(one["seeds"])==set(seeds)
        assert all(set(x)==set(groups) for x in one["seeds"].values())
        assert np.array_equal(np.load(p,allow_pickle=False),first)
        data[one["width"]]=np.array([[one["seeds"][s][g] for g in groups] for s in seeds])
    n=data[1024][...,0]
    assert int(n[0].sum())==r[0]["targets"]==first.size
    for a in data.values():
        np.testing.assert_array_equal(a[...,:2],data[1024][...,:2])
    rng=np.random.default_rng(619219)
    group_p=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=16000)
    seed_p=rng.multinomial(3,np.full(3,1/3),size=len(group_p))
    normal=group_p @ n.T

    def interval(delta):
        d=group_p @ delta.T
        return dict(mean=float(delta.sum()/n.sum()),
                    seed_means=(delta.sum(1)/n.sum(1)).tolist(),
                    ci=np.quantile(d.sum(1)/normal.sum(1),[.025,.975]).tolist(),
                    group_seed_ci=np.quantile((d*seed_p).sum(1)/(normal*seed_p).sum(1),[.025,.975]).tolist())
    out={}
    for x,rec in zip(HORIZONS,r,strict=True):
        a=data[x]
        avg=a.sum((0,1))/n.sum()
        out[x]=dict(mean=dict(zip(columns,avg.tolist())),ppl=dict(zip(columns[1:5],np.exp(avg[1:5]).tolist())),
            improvement_over_1024={k:interval(data[1024][...,j]-a[...,j]) for j,k in enumerate(columns) if k in ("fusion","full","adaptive")},
            improvement_over_adaptive=interval(a[...,3]-a[...,4]), diagnostic_elapsed_seconds=rec["elapsed"])
    return dict(targets=r[0]["targets"],groups=groups,paired_seeds=seeds,cropped_npy_sha256=hashlib.sha256(frozen_arrays[0].read_bytes()).hexdigest(),
       identity=r[0]["target_identity"],seal=r[0]["pretrained_seal"],widths=out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.receipts),indent=2,sort_keys=True,allow_nan=False)+"\n")
