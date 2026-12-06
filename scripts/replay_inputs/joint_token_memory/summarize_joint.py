"""Aggregate matched training trajectories, body changes and geometric writes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS=(220517,220531,220549)
ARMS=("wider_lexical","dot","silu","product")
ROLES=("test","book","fr")
FINAL="1024"


def read(p):
    return json.loads(p.read_text())


def summarize(root):
    seal=hashlib.sha256((root/"SEALED.json").read_bytes()).hexdigest()
    panels={}
    for role in ROLES:
        groups=None
        arrays={}
        for arm in ARMS:
            sample=[]
            for seed in SEEDS:
                f=read(root/"opened"/f"{seed}-{arm}.json")
                assert f["seal"]==seal and f["final"]==FINAL
                r=f["result"][FINAL][role]
                hosts=sorted(r)
                if groups is None:
                    groups=hosts
                assert hosts==groups
                sample.append(np.asarray([r[g] for g in groups],dtype=np.float64))
            arrays[arm]=np.stack(sample)
        n=len(groups)
        rng=np.random.default_rng(622837)
        host_draw=rng.multinomial(n,np.full(n,1/n),size=20000)
        seed_draw=rng.multinomial(3,np.full(3,1/3),size=len(host_draw))
        target=arrays[ARMS[0]][...,0]
        panel={}
        for arm,d in arrays.items():
            assert np.array_equal(d[...,0],target)
            a=d.sum(axis=(0,1))
            panel[arm]=dict(nll=a[2]/a[0],cropped=a[3]/a[0],lexical=a[4]/a[0],ppl=np.exp(a[2]/a[0]),
                bits_per_byte=a[2]/a[1]/np.log(2),coverage=a[5]/a[0],novel=a[6]/a[0],mean_gate=a[9]/a[0],
                causal=float(a[11]/a[10]) if a[10] else None,causal_targets=int(a[10]/3))
        wide=arrays["wider_lexical"]
        p=arrays["dot"]
        delta=wide[...,2]-p[...,2]
        body=wide[...,3]-p[...,3]
        live=(p[...,3]-p[...,2])-(wide[...,3]-wide[...,2])
        np.testing.assert_allclose(delta,body+live,rtol=0,atol=5e-10)
        def interval(vals):
            numer=host_draw@vals.T
            den=host_draw@target.T
            pair=numer.sum(1)/den.sum(1)
            both=(numer*seed_draw).sum(1)/(den*seed_draw).sum(1)
            return dict(mean=float(vals.sum()/target.sum()),
                  paired_group=np.quantile(pair,[.025,.975]).tolist(),
                  paired_group_and_seed=np.quantile(both,[.025,.975]).tolist(),
                  per_seed=(vals.sum(1)/target.sum(1)).tolist())
        panels[role]=dict(groups=n,targets=int(target.sum()/3),arms=panel,
            dot_gain=interval(delta),body_contribution=interval(body),live_read_contribution=interval(live))
    traces={}
    for arm in ARMS:
        rows=[]
        for seed in SEEDS:
            p=root/"runs"/f"{seed}-{arm}.json"
            runs=read(p)
            rows.append(dict(seed=seed,selected=runs["selected"],variants={age:dict(loss=v["dev"]["loss"],
                body=v["dev"]["body_nll"],coverage=v["dev"]["coverage"],gate=v["dev"]["mean_gate"],
                exposures=v["exposures"],time=v["duration"],peak=v["peak"]) for age,v in runs["ages"].items()}))
        traces[arm]=rows
    return dict(seal=seal,final_age=FINAL,panels=panels,tracks=traces)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(summarize(a.root),indent=2,sort_keys=True,allow_nan=False)+"\n")
