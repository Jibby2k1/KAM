"""Expose supplied byte plausibility under two causal contexts and exact base probabilities."""
import argparse
from pathlib import Path

import numpy as np

from native_count import MAX_ORDER, raw, train
from native_tape import SPAN,TARGETS,sha,write
from signed import read
from strong_features import PANEL_SPLIT,probabilities,wire

SLOTS=24
NEAR=16


def batch(rows,banks,model,strength,order,offset):
    B=len(rows)
    n=B*TARGETS
    time=np.arange(SPAN,SPAN+TARGETS)[None,:,None]
    bank=np.concatenate((banks[:,:,0,:NEAR],banks[:,:,1,:SLOTS-NEAR]),axis=2).reshape(n,SLOTS,2)
    age,depth=bank[:,:,0],bank[:,:,1]
    valid=depth>0
    far=(age>128)&valid
    location=time-age.astype(int).reshape(B,TARGETS,SLOTS)
    altered=far&(np.arange(SLOTS)[None,:]%2==0)
    supplied=location+offset*altered.reshape(B,TARGETS,SLOTS)
    keep=valid.reshape(B,TARGETS,SLOTS)
    assert (supplied[keep]<np.broadcast_to(time,supplied.shape)[keep]).all()
    value=np.take_along_axis(rows[:,None,:],np.where(keep,supplied,0),axis=2).reshape(n,SLOTS)
    raw_context=np.lib.stride_tricks.sliding_window_view(rows,MAX_ORDER,axis=1)
    obs=raw_context[:,SPAN-MAX_ORDER:SPAN-MAX_ORDER+TARGETS].reshape(n,MAX_ORDER)
    y=rows[:,-TARGETS:].reshape(n)
    probs=probabilities(obs,np.column_stack((y,value)),model,strength,order)
    p,emitted=probs[:,0],probs[:,1:]
    start=location.reshape(n,SLOTS)
    source_ok=far&(start>=MAX_ORDER)
    row_id=np.repeat(np.arange(B),TARGETS)[:,None]
    i,j=np.nonzero(source_ok)
    source_ctx=rows[row_id[i,0,None],start[i,j,None]+np.arange(-MAX_ORDER,0)]
    source_log=np.zeros((n,SLOTS))
    if len(i):
        source_log[i,j]=np.log(probabilities(source_ctx,value[i,j,None],model,strength,order)[:,0])
    gold=valid&(y[:,None]==value)
    eq=(value[:,:,None]==value[:,None,:])&valid[:,None,:]
    first=valid&~(eq&np.tril(np.ones((SLOTS,SLOTS),bool),-1)).any(2)
    support=(emitted*first).sum(1)
    assert (support<=1+1e-12).all()
    log_age=np.log2(np.maximum(age,8))/11
    logits=.70*depth-.35*log_age*11
    safe=np.where(valid,logits,-1e9)
    w=np.exp(safe-safe.max(1,keepdims=True))*valid
    w/=np.maximum(w.sum(1,keepdims=True),1e-30)
    agreement=(eq*w[:,None,:]).sum(2)*valid
    query_log=np.log(emitted)
    features=np.stack((query_log/7, agreement-w, depth/8, log_age,
                       source_log/7, (source_log-query_log)*source_ok/7),axis=2).astype(np.float32)
    # The last two columns are excluded from the query-only control.
    # None of these columns depends on y or on the record's original value.
    gate=np.stack((np.ones(n),support,np.where(valid,emitted,0).max(1),
                   (w*depth/8).sum(1),agreement.max(1),(w*far).sum(1)),1).astype(np.float32)
    rank=np.stack((depth/8,log_age,agreement,np.maximum(query_log,-14)/7,
                   (depth/8)*np.maximum(query_log,-14)/7),2).astype(np.float32)
    return dict(p=p,values=value,emitted=emitted,first=first,support=support,gold=gold,
                active=valid.any(1),valid=valid,far=far,gate=gate,rank=rank,source_ok=source_ok,
                logits=logits.astype(np.float32),verify=features)


def save_features(out,key,rows,banks,groups,count,selected,offset):
    fields={}
    for at in range(0,len(rows),128):
        info=batch(rows[at:at+128],banks[at:at+128],count,selected["strength"],selected["order"],offset)
        for k,v in info.items():
            fields.setdefault(k,[]).append(v)
    a={k:np.concatenate(v) for k,v in fields.items()}
    path=out/f"{key}.npz"
    np.savez(path,docs=np.repeat(groups,TARGETS),**a)
    return dict(file=sha(path),targets=len(a["p"]),articles=len(np.unique(groups)),offset=offset)


def main(native,opened,fresh,out,role):
    chosen=native/"run"/"count-fit.json"
    selector=read(chosen)
    assert selector["tape"]==sha(native/"tape"/"receipt.json")
    model=train(raw(native/"tape","train")[0])
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    if role=="dev":
        rows,banks,groups=wire(native/"tape","validation")
        ids=np.random.default_rng(PANEL_SPLIT).permutation(np.unique(groups))
        domains=[]
        for name,pick in (("fit",ids[:40]),("cal",ids[40:])):
            sel=np.isin(groups,pick)
            domains.append((name,rows[sel],banks[sel],groups[sel]))
        shifts=(0,1,2)
        source=sha(native/"tape"/"receipt.json")
    else:
        prior=opened if role=="opened" else fresh
        names=("wiki","crec") if role=="opened" else ("book","crec")
        domains=[(d,*wire(prior,d)) for d in names]
        shifts=(0,1) if role=="opened" else (0,1,3)
        source=sha(prior/"receipt.json")
    roles={}
    for name,r,b,d in domains:
        for shift in shifts:
            if name=="cal" and shift==2:
                continue
            key=f"{name}-{shift}"
            filename=key if role=="dev" else f"{role}-{key}"
            roles[key]=save_features(out,filename,r,b,d,model,selector,shift)
            if role!="dev":
                roles[key]["path"]=f"{filename}.npz"
    write(out/f"{role}-features.json",dict(count=sha(chosen),source=source,roles=roles))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("native","opened","fresh","out"):
        ap.add_argument(name,type=Path)
    ap.add_argument("role",choices=("dev","opened","fresh"))
    a=ap.parse_args()
    main(a.native,a.opened,a.fresh,a.out,a.role)
