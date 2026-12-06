"""Prepare fixed causal byte counts and cache features with independent fit/calibration roles."""
import argparse
import json
import hashlib
from time import perf_counter
from pathlib import Path

import numpy as np

from count_model import lookup
from native_count import MAX_ORDER, raw, train
from native_tape import SPAN, TARGETS, sha, write

PANEL_SPLIT = 381022
SLOTS = 24


def wire(root, role):
    d=json.loads((root/"receipt.json").read_text())
    path=root/f"{role}.npz"
    assert sha(path)==d["roles"][role]["sha256"]
    with np.load(path,allow_pickle=False) as a:
        return tuple(a[k] for k in ("raw","bank","docs"))


def probabilities(data, candidates, model, smoothing, order):
    """Return only requested coordinates of the full normalized count prediction."""
    prior,tables=model
    y=candidates.astype(np.uint64)
    p=prior[y]
    context=np.zeros(len(data),dtype=np.uint64)
    for i,(keys,counts,parents,totals) in enumerate(tables[:order],1):
        context |= data[:,MAX_ORDER-i].astype(np.uint64) << np.uint64(8*(i-1))
        code=(context[:,None]<<np.uint64(8)) | y
        hit=lookup(keys,counts,code)
        mass=lookup(parents,totals,context)
        p=(hit+smoothing*p)/(mass[:,None]+smoothing)
    return p


def features(rows,banks,model,smoothing,order,shift=False):
    n=len(rows)*TARGETS
    raw_context=np.lib.stride_tricks.sliding_window_view(rows,MAX_ORDER,axis=1)
    context=raw_context[:,SPAN-MAX_ORDER:SPAN-MAX_ORDER+TARGETS].reshape(n,MAX_ORDER)
    y=rows[:,-TARGETS:].reshape(n)
    bank=np.concatenate((banks[:,:,0,:16],banks[:,:,1,:8]),axis=2).reshape(n,SLOTS,2)
    age,depth=bank[:,:,0],bank[:,:,1]
    valid=depth>0
    locations=np.arange(SPAN,SPAN+TARGETS)[None,:,None]-age.astype(int).reshape(len(rows),TARGETS,SLOTS)
    if shift:
        change=(age>128)&valid&(np.arange(SLOTS)[None,:]%2==0)
        locations=locations+change.reshape(locations.shape)
        assert np.all(locations[change.reshape(locations.shape)] <
                      np.broadcast_to(np.arange(SPAN,SPAN+TARGETS)[None,:,None],locations.shape)[change.reshape(locations.shape)])
    locations=np.where(valid.reshape(locations.shape),locations,0)
    values=np.take_along_axis(rows[:,None,:],locations,axis=2).reshape(n,SLOTS)
    probability=probabilities(context,np.column_stack((y,values)),model,smoothing,order)
    base, emitted=probability[:,0],probability[:,1:]
    mask=valid & (values==y[:,None])
    near=(age<=128)&valid
    far=(age>128)&valid
    same=(values[:,:,None]==values[:,None,:]) & valid[:,None,:]
    # Count each emitted label once for P(S), even when many records vote for it.
    first=valid & ~(same & np.tril(np.ones((24,24),bool),-1)).any(axis=2)
    support=(emitted*first).sum(axis=1)
    peak=np.where(valid,emitted,0).max(axis=1)
    assert np.all(support<=1+1e-12) and np.all(support>=np.where(mask.any(1),base,0)-1e-14)
    normalized_age=np.log2(np.maximum(age,8))/11
    s=.70*depth-.35*normalized_age*11
    w=np.exp(np.where(valid,s,-1e9)-np.where(valid,s,-1e9).max(axis=1,keepdims=True))*valid
    w/=np.maximum(w.sum(axis=1,keepdims=True),1e-30)
    vote=(same*w[:,None,:]).sum(axis=2)*valid
    depth_mean=(w*depth/8).sum(axis=1)
    far_mean=(w*far).sum(axis=1)
    agree=vote.max(axis=1)
    gate_feat=np.stack((np.ones(n),support,peak,depth_mean,agree,far_mean,
                        depth_mean*peak,(1-agree)*far_mean),axis=1)
    rank_feat=np.stack((depth/8, normalized_age, vote, np.maximum(np.log(emitted),-14)/7,
                        (depth/8)*np.maximum(np.log(emitted),-14)/7),axis=2)
    return dict(p=base, support=support, rank=rank_feat.astype(np.float32), logits=s.astype(np.float32),
                gate=gate_feat.astype(np.float32), values=values, gold=mask, valid=valid, far=far, active=valid.any(1),
                depth=depth.max(axis=1), near_hit=(mask&near).any(1), far_hit=(mask&far).any(1))


def save(root,role,rows,banks,groups,model,selected,unique_check=False,shift=False):
    blocks={}
    started=perf_counter()
    for i in range(0,len(rows),192):
        chunk=features(rows[i:i+192],banks[i:i+192],model,selected["strength"],selected["order"],shift=shift)
        for k,v in chunk.items():
            blocks.setdefault(k,[]).append(v)
    output={k:np.concatenate(v) for k,v in blocks.items()}
    if unique_check:
        reference = probabilities(
            np.lib.stride_tricks.sliding_window_view(rows[:2],MAX_ORDER,axis=1)
              [:,SPAN-MAX_ORDER:SPAN-MAX_ORDER+TARGETS].reshape(-1,MAX_ORDER),
            np.broadcast_to(np.arange(256),(2*TARGETS,256)),
            model,selected["strength"],selected["order"])
        np.testing.assert_allclose(reference.sum(1),1,rtol=0,atol=1e-12)
        y=rows[:2,-TARGETS:].reshape(-1)
        np.testing.assert_array_equal(reference[np.arange(2*TARGETS),y],output["p"][:2*TARGETS])
    path=root/f"{role}.npz"
    np.savez(path,docs=np.repeat(groups,TARGETS),**output)
    return dict(targets=len(output["p"]),documents=len(np.unique(groups)),sha256=sha(path),
                support=int(output["gold"].any(1).sum()),active=int(output["active"].sum()),
                seconds=perf_counter()-started)


def main(tape,external,count,out,stage):
    out.mkdir(mode=0o700,exist_ok=True)
    selected=json.loads(count.read_text())
    assert selected["tape"]==sha(tape/"receipt.json") and selected["order"]==7 and selected["strength"]==64
    fit_model=train(raw(tape,"train")[0])
    stage_info={"base":sha(count),"count_tape":sha(tape/"receipt.json"),"roles":{}}
    if stage=="fit":
        r,b,d=wire(tape,"validation")
        ids=np.random.default_rng(PANEL_SPLIT).permutation(np.unique(d))
        assert len(ids)==60
        for role,split in (("fit",ids[:40]),("cal",ids[40:])):
            keep=np.isin(d,split)
            stage_info["roles"][role]=save(out,role,r[keep],b[keep],d[keep],fit_model,selected,True)
        stage_info["article_split"]=hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()
    else:
        ext=external/"receipt.json"
        assert json.loads(ext.read_text())["original"]==stage_info["count_tape"]
        stage_info["held"]=sha(ext)
        for role in ("book","crec"):
            r,b,d=wire(external,role)
            stage_info["roles"][role]=save(out,role,r,b,d,fit_model,selected,True)
    write(out/f"{stage}-features.json",stage_info)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("timeseries","external","count_fit","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("stage",choices=("fit","held"))
    a=cli.parse_args()
    main(a.timeseries,a.external,a.count_fit,a.out,a.stage)
