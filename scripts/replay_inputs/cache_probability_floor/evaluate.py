"""Evaluate unopened source panels, matched value interventions, and the all-byte floor."""
import argparse
from pathlib import Path

import numpy as np

from guard import prepare,proposal,repair,verify_vote
from held import snapshot
from native_tape import SPAN,TARGETS,sha,write
from signed import SEEDS,read
from verifier import MODES,load

BUDGET=.15
STRATA=("all","retained","lost","gained","neither","miss")
COLS=("n","nll","repair_nll","uniform_nll","guard_repair_tv","guard_active")


def dense_replay(model,selector,opened,fresh,stage,domain,data,w,g,q,sparse):
    """Audit dense vocabulary probabilities on four actual source windows."""
    from native_count import MAX_ORDER
    from strong_features import probabilities,wire
    source=opened if stage=="opened" else fresh
    r,_,_=wire(source,domain)
    r=r[:4]
    n=len(r)*TARGETS
    obs=np.lib.stride_tricks.sliding_window_view(r,MAX_ORDER,axis=1)
    obs=obs[:,SPAN-MAX_ORDER:SPAN-MAX_ORDER+TARGETS].reshape(n,MAX_ORDER)
    b=probabilities(obs,np.broadcast_to(np.arange(256),(n,256)),model,selector["strength"],selector["order"])
    np.testing.assert_allclose(b.sum(1),1.,rtol=0,atol=2e-12)
    y=r[:,-TARGETS:].reshape(n)
    np.testing.assert_array_equal(b[np.arange(n),y],data["p"][:n])
    values=data["values"][:n]
    C=np.zeros_like(b)
    np.add.at(C,(np.arange(n)[:,None],values),w[:n])
    in_set=np.zeros_like(b,dtype=bool)
    np.logical_or.at(in_set,(np.arange(n)[:,None],values),data["valid"][:n])
    independently_summed=(b*in_set).sum(1)
    S=data["support"][:n]
    np.testing.assert_allclose(independently_summed,S,rtol=0,atol=2e-14)
    # Audit the dense sum independently, then share its verified support
    # scalar. Different summation orders can otherwise amplify roundoff in
    # division by the small complement of a near-certain support event.
    ratio=np.where(in_set,q[:n,None]/np.maximum(S[:,None],1e-300),
                   (1-q[:n,None])/(1-S[:,None]))
    p=b*ratio
    Q=np.where(in_set,p*(1-g[:n,None])+(q[:n]*g[:n])[:,None]*C,p)
    rho=np.exp(-BUDGET)
    s=np.maximum(Q-rho*b,0)
    answer=rho*b+(1-rho)*s/s.sum(1,keepdims=True)
    np.testing.assert_allclose(Q.sum(1),1.,rtol=0,atol=2e-12)
    np.testing.assert_allclose(answer[np.arange(n),y],sparse["repair"][:n],rtol=0,atol=1e-12)
    np.testing.assert_allclose((answer/b).min(1),sparse["minimum"][:n],rtol=0,atol=1e-11)
    return n


def cut(data,w,g,q):
    ok=data["gold"]
    wrong=data["far"]&data["valid"]&~ok
    dest_idx=wrong.argmax(1)
    dest=data["values"][np.arange(len(w)),dest_idx]
    gold_donor=data["far"]&ok
    sham_donor=wrong&(data["values"]!=dest[:,None])
    gold_total=(w*gold_donor).sum(1)
    sham_total=(w*sham_donor).sum(1)
    dose=np.minimum(gold_total,sham_total)
    qualifying=dose>0
    raw=proposal(data,w,g,q)
    repaired=raw.copy()
    change=q*g*dose
    repaired-=change
    # Simulate the wrong-value transfer explicitly. Neither endpoint is
    # the target, and the recipient already exists in the frozen support.
    sham_gold=(w*ok).sum(1)
    moved=w*sham_donor*(dose/np.maximum(sham_total,1e-300))[:,None]
    check_gold=((w-moved)*ok).sum(1)+moved.sum(1)*ok[np.arange(len(w)),dest_idx]
    sham=raw+q*g*(check_gold-sham_gold)
    np.testing.assert_allclose(sham,raw,rtol=0,atol=2e-14)
    np.testing.assert_allclose(repaired+change,raw,rtol=0,atol=2e-14)
    return qualifying,np.log(raw)-np.log(repaired)


def stored_stats(data,clean_hit,w,g,q):
    p=repair(data,w,g,q,BUDGET)
    hit=data["gold"].any(1)
    flags=(np.ones(len(hit),bool),hit&clean_hit,clean_hit&~hit,hit&~clean_hit,~hit&~clean_hit,~hit)
    rows=np.column_stack((np.ones(len(hit)),-np.log(p["raw"]),-np.log(p["repair"]),-np.log(p["uniform"]),
                          p["total_variation"],p["adjusted"]))
    ids,doc=np.unique(data["docs"],return_inverse=True)
    stats=[]
    for chosen in flags:
        stats.append(np.column_stack([np.bincount(doc[chosen],weights=v[chosen],minlength=len(ids)) for v in rows.T]))
    use,cost=cut(data,w,g,q)
    changes=np.column_stack((np.bincount(doc[use],minlength=len(ids)),
                             np.bincount(doc[use],weights=cost[use],minlength=len(ids))))
    return dict(docs=ids.tolist(),stats=np.stack(stats,axis=1).tolist(),dose=changes.tolist(),
           worst_all_byte=float(np.max(-np.log(p["minimum"]))),
           worst_actual_target=float((np.log(data["p"])-np.log(p["repair"])).max()),arrays=p)


def pairs(clean,edit,coef):
    diff=(clean["verify"][:,:,:len(coef)]-edit["verify"][:,:,:len(coef)])@coef
    flag=(clean["values"]!=edit["values"])&clean["source_ok"]&edit["source_ok"]
    docs=np.unique(clean["docs"])
    out=[]
    for d in docs:
        section=(clean["docs"]==d)[:,None]&flag
        values=diff[section]
        out.append([len(values),float(np.sum(values>0)+.5*np.sum(values==0)),
                    float(np.logaddexp(0.,-values).sum())])
    return out


def evaluate(inputs,run,prior,native,opened,fresh,seed):
    seal=read(run/"SEAL.json")
    oldseal=prior/"run"/"SEAL.json"
    assert seal["prior"]==sha(oldseal)
    f=run/f"fit-{seed}.json"
    assert seal["fits"][f.name]==sha(f)
    m=read(f)["controllers"]
    earlier=read(oldseal)
    old,free=[snapshot(prior,earlier,seed,k) for k in ("preserve","free")]
    audit_model = None
    count_options = None
    if seed==SEEDS[0]:
        from native_count import raw,train
        audit_model=train(raw(native/"tape","train")[0])
        count_options=read(native/"run"/"count-fit.json")
    results={}
    for stage,domains,shifts in (("opened",("wiki","crec"),(0,1)),("fresh",("book","crec"),(0,1,3))):
        assert seal["features"][stage]==sha(inputs/f"{stage}-features.json")
        for domain in domains:
            a=load(inputs,stage,f"{domain}-0")
            clean_hit=a["gold"].any(1)
            for offset in shifts:
                d=a if not offset else load(inputs,stage,f"{domain}-{offset}")
                assert np.array_equal(a["p"],d["p"]) and np.array_equal(a["docs"],d["docs"])
                assert np.array_equal(a["valid"],d["valid"]) and np.array_equal(a["far"],d["far"])
                assert np.array_equal(a["values"][~a["far"]],d["values"][~d["far"]])
                w,g,q=prepare(d,old,free)
                result={}
                methods=("unverified",) if stage=="opened" else ("unverified",*MODES)
                for mode in methods:
                    if mode=="unverified":
                        current=w
                    else:
                        coef=np.asarray(m[mode]["coefficients"])
                        current=verify_vote(d,w,coef,m[mode]["selected"])
                    report=stored_stats(d,clean_hit,current,g,q)
                    details=report.pop("arrays")
                    if seed==SEEDS[0] and mode=="unverified":
                        report["dense_checks"]=dense_replay(audit_model,count_options,opened,fresh,stage,domain,d,current,g,q,details)
                    if offset and mode!="unverified":
                        report["classification"]=pairs(a,d,coef)
                    result[mode]=report
                results[f"{stage}/{domain}/{offset}"]=result
    write(run/f"held-{seed}.json",dict(seed=seed,seal=sha(run/"SEAL.json"),conditions=results,
                                      strata=STRATA,columns=COLS,budget=BUDGET))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("features","run","prior","native","opened","fresh"):
        p.add_argument(name,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    evaluate(a.features,a.run,a.prior,a.native,a.opened,a.fresh,a.seed)
