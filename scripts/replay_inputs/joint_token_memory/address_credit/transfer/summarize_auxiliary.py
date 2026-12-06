"""Apply the sealed address-credit decision on both new source panels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS=(220517,220531,220549)
ARMS=("dot","positive","sham")


def read(path):
    return json.loads(path.read_text())


def interval(delta, denom, draws, seeds):
    n=draws@denom.T
    s=draws@delta.T
    return dict(mean=float(delta.sum()/denom.sum()),
                source_ci=np.quantile(s.sum(1)/n.sum(1),[.025,.975]).tolist(),
                source_seed_ci=np.quantile((s*seeds).sum(1)/(n*seeds).sum(1),[.025,.975]).tolist(),
                by_seed=(delta.sum(1)/denom.sum(1)).tolist())


def summarize(path):
    lock=path/"SEALED.json"
    digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    stage=read(lock)
    assert stage["auxiliary"]["positive"]
    assert len(stage["auxiliary"]["opened"])==9
    rows={}
    for a in ARMS:
        rows[a]=[]
        for s in SEEDS:
            x=read(path/"scores"/"auxiliary"/f"{s}-{a}.json")
            assert x["seed"]==s and x["arm"]==a and x["mode"]=="auxiliary" and x["seal"]==digest
            assert x["step"]=="1024" and set(x["roles"])=={"book","fr"}
            rows[a].append(x["roles"])
    report={}
    for role in ("book","fr"):
        g=sorted(rows["dot"][0][role])
        assert len(g)==8
        for a in rows.values():
            assert all(set(x[role])==set(g) for x in a)
        stats={a:np.array([[x[role][k] for k in g] for x in rs]) for a,rs in rows.items()}
        positive=stats["positive"]
        n=positive[...,0]
        eligible=positive[...,6]
        assert np.all(n==8192)
        assert all(np.array_equal(a[...,0],n) and np.array_equal(a[...,6],eligible) for a in stats.values())
        rng=np.random.default_rng(371729)
        draws=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=20000)
        seeds=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=len(draws))
        metrics={}
        for a,x in stats.items():
            count,loss,body,lex,gate,hit,miss,new,miss_loss,miss_lex,dose,effect=x.sum((0,1))
            assert 0<=dose<=count and 0<=new<=miss<=count
            metrics[a]=dict(nll=loss/count,ppl=float(np.exp(loss/count)),cropped=body/count,lexical=lex/count,
                total_coverage=hit/count,eligible_recovery=new/miss,eligible_loss=miss_loss/miss,
                gate=gate/count,edits=dose/len(SEEDS),mean_edit_increase=effect/dose if dose else None)
        compare={}
        for name in ("dot","sham"):
            control=stats[name]
            total=control[...,1]-positive[...,1]
            body=control[...,2]-positive[...,2]
            read_gain=(positive[...,2]-positive[...,1])-(control[...,2]-control[...,1])
            np.testing.assert_allclose(total,body+read_gain,rtol=0,atol=1e-10)
            contrast={}
            for key,raw,den in (("loss_gain",total,n),("crop_gain",body,n),("live_gain",read_gain,n),
                                 ("eligible_gain",positive[...,7]-control[...,7],eligible)):
                contrast[key]=interval(raw,den,draws,seeds)
            compare[name]=contrast
        decision={name:all(x[k]["mean"]>=margin and x[k]["source_ci"][0]>0 and
                     sum(v>0 for v in x[k]["by_seed"])>=2
                     for k,margin in (("loss_gain",.002),("eligible_gain",.02))) for name,x in compare.items()}
        report[role]=dict(groups=g,targets=int(n[0].sum()),eligible=int(eligible[0].sum()),metrics=metrics,
            comparisons=compare,advances=decision)
    return dict(seal=digest,roles=report,advances=all(all(r["advances"].values()) for r in report.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.receipts),sort_keys=True,indent=2,allow_nan=False)+"\n")
