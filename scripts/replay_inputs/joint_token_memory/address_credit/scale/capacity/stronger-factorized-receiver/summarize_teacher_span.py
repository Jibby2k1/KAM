"""Audit context-oracle projections and compute grouped, seed-paired intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS=(220517,220531,220549)
ARMS=("factorized","mixture","adapter_only")
CASES=("short","full","projected","complement","random_matched","shuffled_matched")
PAIRS=(("short","full"),("short","projected"),("short","complement"),
       ("random_matched","projected"),("shuffled_matched","projected"))
TARGETS=128
DRAWS=10000


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def run(root):
    source=root/"joint"/"teacher_span"
    rows=[]
    stamps={}
    for seed in SEEDS:
        f=source/f"{seed}.json"
        one=read(f)
        assert one["source"]=="archival-validation" and one["seed"]==seed
        assert one["targets"]==16384 and one["order"]==list(CASES)
        assert one["prior_receipt"]==sha(root/"joint"/str(seed)/"receipt.json")
        assert one["code"]==sha(root/"replay_stronger_teacher_span.py")
        assert one["protocol"]==sha(root/"STRONGER_TEACHER_SPAN.md")
        stamps[str(seed)]=sha(f)
        rows.append(one)
    g=np.array(rows[0]["window_groups"])
    assert g.shape==(128,) and all(r["window_groups"]==g.tolist() for r in rows)
    groups=np.unique(g)
    assert len(groups)>1
    buckets=g[None,:]==groups[:,None]
    counts=buckets.sum(-1)*TARGETS
    rng=np.random.default_rng(348106)
    sampled=rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=DRAWS)
    seeds=rng.multinomial(len(SEEDS),[1/len(SEEDS)]*len(SEEDS),size=DRAWS)
    denom=(sampled@counts)*len(SEEDS)
    output={}
    endpoints=None
    for a in ARMS:
        loss=np.array([r["window_losses"][a] for r in rows])
        assert loss.shape==(3,128,len(CASES))
        if endpoints is None:
            endpoints=loss[:,:,0:2].copy()
        else:
            np.testing.assert_allclose(loss[:,:,0:2],endpoints,atol=0,rtol=0)
        audit=np.array([[r["measures"][a]["nll"][k] for k in CASES] for r in rows])
        np.testing.assert_allclose(loss.sum(1)/16384,audit,atol=2e-12,rtol=0)
        paired={}
        for left,right in PAIRS:
            gain=loss[:,:,CASES.index(left)]-loss[:,:,CASES.index(right)]
            per_group=gain@buckets.T
            point=gain.sum(1)/16384
            draws=(sampled@per_group.T*seeds).sum(1)/denom
            paired[f"{left}_vs_{right}"]=dict(gain=float(point.mean()),seed_gains=point.tolist(),
                          interval=np.quantile(draws,[.025,.975]).tolist())
        fractions=[r["measures"][a]["energy_fraction"] for r in rows]
        output[a]=dict(nll=dict(zip(CASES,audit.mean(0).tolist(),strict=True)),
                       energy_fraction=float(np.mean(fractions)),seed_energy_fractions=fractions,
                       comparisons=paired)
    return dict(targets=128*TARGETS,groups=len(groups),draws=DRAWS,source="archival-validation",
                receipts=stamps,arms=output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt_root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    result=run(a.receipt_root)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
