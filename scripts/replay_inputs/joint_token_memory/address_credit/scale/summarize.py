"""Apply the sealed larger-run held and optimizer-time comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS=(220517,220531,220549)
ARMS=("dot","positive","sham","wider_lexical","short","wide")
AGES=(0,1024,2048,4096,8192)
ROLES=("native","book","fr")
PROBS=("less_than_001","001_to_01","at_least_01")


def read(path):
    return json.loads(path.read_text())


def interval(delta, denominator, host_draw, seed_draw):
    n=host_draw@denominator.T
    s=host_draw@delta.T
    return dict(mean=float(delta.sum()/denominator.sum()),
        source_ci=np.quantile(s.sum(1)/n.sum(1),[.025,.975]).tolist(),
        source_seed_ci=np.quantile((s*seed_draw).sum(1)/(n*seed_draw).sum(1),[.025,.975]).tolist(),
        seeds=(delta.sum(1)/denominator.sum(1)).tolist())


def row_metrics(rows):
    n,b,ll,c,lex,hit,novel,eligible,found,remove,delta=rows.sum((0,1))
    if not n:
        return dict(targets=0,nll=None)
    return dict(targets=int(n/len(SEEDS)),nll=float(ll/n),ppl=float(np.exp(ll/n)),bits_per_byte=float(ll/b/np.log(2)),
                body_nll=float(c/n),lexical_nll=float(lex/n),shortlist_support=float(hit/n),
                novel=float(novel/n),
                eligible=int(eligible/len(SEEDS)),recovery=float(found/eligible) if eligible else None,
                edit_targets=float(remove/len(SEEDS)),edit_delta=float(delta/remove) if remove else None)


def metrics(data,role,groups):
    def available(arm,steps,stratum):
        return np.array([[r["roles"][str(t)][role][stratum][k] for k in groups]
                        for r,t in zip(data[arm],steps,strict=True)])
    return available


def compare(raw, draw, seeds):
    good=raw["positive"]
    n=good[...,0]
    eligible=good[...,7]
    assert all(np.array_equal(x[...,0:2],good[...,0:2]) and np.array_equal(x[...,7],eligible) for x in raw.values())
    assert np.all(eligible.sum(1)>0)
    out={}
    for control,rows in raw.items():
        if control=="positive":
            continue
        delta=rows[...,2]-good[...,2]
        body=rows[...,3]-good[...,3]
        read_gain=(good[...,3]-good[...,2])-(rows[...,3]-rows[...,2])
        lexical_gain=(good[...,3]-good[...,4])-(rows[...,3]-rows[...,4])
        geometric_gain=(good[...,4]-good[...,2])-(rows[...,4]-rows[...,2])
        np.testing.assert_allclose(read_gain,lexical_gain+geometric_gain,atol=1e-10,rtol=0)
        np.testing.assert_allclose(delta,body+read_gain,atol=1e-10,rtol=0)
        out[control]={
            "likelihood":interval(delta,n,draw,seeds),
            "body":interval(body,n,draw,seeds),
            "live":interval(read_gain,n,draw,seeds),
            "lexical_read":interval(lexical_gain,n,draw,seeds),
            "geometric_read":interval(geometric_gain,n,draw,seeds),
            "eligible_recovery":interval(good[...,8]-rows[...,8],eligible,draw,seeds),
        }
    return out


def summarize(study):
    seal_path=study/"SEALED.json"
    seal=read(seal_path)
    label=hashlib.sha256(seal_path.read_bytes()).hexdigest()
    data={}
    fits={}
    for arm in ARMS:
        data[arm]=[]
        fits[arm]=[]
        for seed in SEEDS:
            source=study/"runs"/f"{seed}-{arm}.json"
            result=read(study/"scores"/f"{seed}-{arm}.json")
            assert hashlib.sha256(source.read_bytes()).hexdigest()==seal["fits"][f"{seed}-{arm}"]
            fit=read(source)
            assert (result["arm"],result["seed"],result["seal"])==(arm,seed,label)
            assert set(result["roles"])==set(fit["age_marks"])
            data[arm].append(result)
            fits[arm].append(fit)
    hardware=sorted({x["gpu"] for rows in fits.values() for x in rows})
    hold={}
    timing={}
    for r in ROLES:
        group=sorted(data["dot"][0]["roles"]["0"][r]["all"])
        get=metrics(data,r,group)
        rng=np.random.default_rng(760134)
        p=rng.multinomial(len(group),np.full(len(group),1/len(group)),size=12000).astype(float)
        s=rng.multinomial(3,np.full(3,1/3),size=len(p))
        arm_scores={}
        for step in AGES:
            step_labels=[step]*len(SEEDS)
            raw={a:get(a,step_labels,"all") for a in ARMS}
            assert np.all(raw["dot"][...,0].sum(1)==(196608 if r=="native" else 65536))
            arm_scores[step]=dict(metrics={a:row_metrics(m) for a,m in raw.items()},
                                  contrasts=compare(raw,p,s))
        last=[AGES[-1]]*len(SEEDS)
        confidence={a:{v:row_metrics(get(a,last,v)) for v in PROBS} for a in ARMS}
        hold[r]=dict(group_count=len(group),fixed_age=arm_scores,final_confidence=confidence)
        time_role={}
        for mark in ("10","30"):
            use={a:[x["wall_marks"][mark]["step"] for x in fit] for a,fit in fits.items()
                 if all(mark in x["wall_marks"] for x in fit)}
            if len(hardware)!=1 or "positive" not in use:
                continue
            raw={a:get(a,step,"all") for a,step in use.items()}
            time_role[mark]=dict(metrics={a:row_metrics(x) for a,x in raw.items()},
                                 contrasts=compare(raw,p,s),updates=use)
        timing[r]=time_role
    final=hold["native"]["fixed_age"][AGES[-1]]["contrasts"]
    primary={a:all(final[a][m]["mean"]>=g and final[a][m]["source_ci"][0]>0 and
                  sum(x>0 for x in final[a][m]["seeds"])>=2
                  for m,g in (("likelihood",.002),("eligible_recovery",.02))) for a in ("dot","sham")}
    cost={a:[dict(seed=audit["seed"],gpu=audit["gpu"],params=audit["n_parameters"],
                  positions=audit["decoder_positions"],optimizer=audit["optimizer_seconds"],elapsed=audit["elapsed_seconds"],
                  timing=audit["wall_marks"],peak=audit["age_marks"][str(AGES[-1])]["device_peak"])
                  for audit in rows] for a,rows in fits.items()}
    return dict(seal=label,panels=hold,optimizer_time=timing,hardware=hardware,training=cost,
                primary=primary,advances=all(primary.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.study),indent=2,sort_keys=True,allow_nan=False)+"\n")
