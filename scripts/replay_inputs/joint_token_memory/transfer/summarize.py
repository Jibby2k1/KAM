"""Summarize all held checkpoints with paired source and seed uncertainty."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS=(220517,220531,220549)
ARMS=("wider_lexical","dot","silu","product","short","wide")
ROLES=("book","fr")
AGE="1024"


def read(p):
    return json.loads(p.read_text())


def block(p,x,y):
    raw=p@x.T
    den=p@y.T
    return raw,den


def infer(x,y,p,r):
    num,den=block(p,x,y)
    grouped=num.sum(1)/den.sum(1)
    seed_h=(num*r).sum(1)/(den*r).sum(1)
    return dict(mean=float(x.sum()/y.sum()),ci=np.quantile(grouped,[.025,.975]).tolist(),
           seed_and_group_ci=np.quantile(seed_h,[.025,.975]).tolist(),
           per_seed=(x.sum(1)/y.sum(1)).tolist())


def summarize(root):
    seal=root/"transfer"/"SEALED.json"
    key=hashlib.sha256(seal.read_bytes()).hexdigest()
    lock=read(seal)
    by_arm={}
    logs={}
    for arm in ARMS:
        subset={}
        dev=[]
        for s in SEEDS:
            label=f"{s}-{arm}"
            log=read(root/"transfer"/"scores"/f"{label}.json")
            assert log["seal"]==key and log["checkpoint"]==lock["checkpoints"][label]
            assert log["age"]==int(AGE) and log["arm"]==arm and log["seed"]==s
            assert all(row for row in log["roles"].values())
            subset[s]=log["roles"]
            folder="dense" if arm in ("short","wide") else "runs"
            receipt=read(root/folder/f"{label}.json")
            at=receipt["ages"][AGE]
            dev.append(dict(seed=s,params=receipt["parameters"],duration=at["duration"],peak=at["peak"],
                            exposures=at["exposures"],gpu=receipt["gpu"],token_window=receipt.get("token_window",256)))
        by_arm[arm]=subset
        logs[arm]=dev
    tests={}
    criteria={}
    for role in ROLES:
        cohort=set(by_arm["dot"][SEEDS[0]][role])
        groups=sorted(cohort)
        rng=np.random.default_rng(623089)
        draws=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=20000)
        seeds=rng.multinomial(3,np.full(3,1/3),size=len(draws))
        data={}
        for arm,rows in by_arm.items():
            assert all(set(rows[s][role])==cohort for s in SEEDS)
            data[arm]=np.stack([np.asarray([rows[s][role][g] for g in groups]) for s in SEEDS])
        n=data["dot"][...,0]
        stats={}
        for arm,d in data.items():
            assert np.array_equal(d[...,0:2],data["dot"][...,0:2])
            x=d.sum((0,1))
            stats[arm]=dict(nll=float(x[2]/x[0]),ppl=float(np.exp(x[2]/x[0])),bits_per_byte=float(x[2]/x[1]/np.log(2)),
                cropped=float(x[3]/x[0]),lexical=float(x[4]/x[0]),
                support=float(x[5]/x[0]),novel_support=float(x[6]/x[0]),
                novel_gain=float((x[8]-x[7])/x[6]) if x[6] else None,
                mean_gate=float(x[9]/x[0]),edited_targets=float(x[10]/len(SEEDS)),
                loss_increase=float(x[11]/x[10]) if x[10] else None)
        dot=data["dot"]
        tests[role]=dict(arms=stats,targets=int(n.sum()/len(SEEDS)),groups=len(groups),comparison={})
        for arm in ARMS:
            if arm=="dot":
                continue
            alt=data[arm]
            main=alt[...,2]-dot[...,2]
            cropped=alt[...,3]-dot[...,3]
            live=(dot[...,3]-dot[...,2])-(alt[...,3]-alt[...,2])
            np.testing.assert_allclose(main,cropped+live,rtol=0,atol=1e-10)
            tests[role]["comparison"][arm]=dict(nll=infer(main,n,draws,seeds),
                    backbone=infer(cropped,n,draws,seeds),live_read=infer(live,n,draws,seeds))
        v=tests[role]["comparison"]
        criteria[role]={a:(v[a]["nll"]["mean"]>=.002 and v[a]["nll"]["ci"][0]>0 and
                             sum(b>0 for b in v[a]["nll"]["per_seed"])>=2)
                        for a in ("wider_lexical","short")}
    return dict(seal=key,stage=AGE,panels=tests,training=logs,decisions=criteria,
                advance=all(all(x.values()) for x in criteria.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root),indent=2,sort_keys=True,allow_nan=False)+"\n")
