"""Bind features in local orientation frames with counterfactual observed anchors."""
import argparse
import importlib.util
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch


SCOPES=("opaque","concatenated","anchored")
HEADS=("affine","silu_both")
SIGNS=np.array(list(product((-1,1),repeat=2)))
CANDIDATES=np.array([-1,1])


def digest(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_base(path, expected):
    assert expected==digest(path)
    info=importlib.util.spec_from_file_location("matched_binding_reader",path)
    module=importlib.util.module_from_spec(info)
    info.loader.exec_module(module)
    return module


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def raw(seed, block, groups, subspace, width):
    rng=np.random.default_rng(seed*191+block)
    subdim=width//2
    frame=np.zeros((2,groups,width))
    noise=np.zeros_like(frame)
    selected=slice(0,subdim) if subspace=="familiar" else slice(subdim,width)
    frame[:,:,selected]=normalize(rng.normal(size=(2,groups,subdim)))
    noise[:,:,selected]=rng.normal(size=(2,groups,subdim))*.45/np.sqrt(subdim)
    noise-=frame*np.sum(noise*frame,axis=-1,keepdims=True)
    # World parity is visible only through the two anchors. Reuse raw views.
    u=np.tile(SIGNS[:,0],4)
    v=np.tile(SIGNS[:,1],4)
    sq=np.repeat(SIGNS[:,0],4)
    sk=np.repeat(SIGNS[:,1],4)
    q=noise[0,:,None]+u[None,:,None]*frame[0,:,None]
    k=noise[1,:,None,None]+v[None,:,None,None]*CANDIDATES[None,None,:,None]*frame[1,:,None,None]
    q_anchor=sq[None,:,None]*frame[0,:,None]
    k_anchor=sk[None,:,None,None]*frame[1,:,None,None]
    target=u*v*sq*sk
    assert np.array_equal(q[:,:4],q[:,4:8]) and np.array_equal(k[:,:4],k[:,4:8])
    assert np.array_equal(target[:4],-target[4:8])
    return (q,k,q_anchor,k_anchor,np.broadcast_to(target,(groups,16)).copy())


def features(scope, arrays, wrong=False):
    q,k,q_anchor,k_anchor,y=arrays
    if wrong:
        q_anchor=-q_anchor
    if scope=="opaque":
        q_anchor=np.zeros_like(q_anchor)
        k_anchor=np.zeros_like(k_anchor)
    tiled_key=np.broadcast_to(k_anchor,k.shape)
    q_scalar=np.sum(q*q_anchor,axis=-1,keepdims=True)
    k_scalar=np.sum(k*tiled_key,axis=-1,keepdims=True)
    if scope=="anchored":
        ideal=(q_scalar[...,0,None]*k_scalar[...,0])
        direction=-1 if wrong else 1
        assert np.max(np.abs(y*(ideal[...,1]-ideal[...,0])-2*direction))<1e-12
    else:
        q_scalar=np.zeros_like(q_scalar)
        k_scalar=np.zeros_like(k_scalar)
    return (torch.from_numpy(np.concatenate([q,q_anchor,q_scalar],axis=-1)),
            torch.from_numpy(np.concatenate([k,tiled_key,k_scalar],axis=-1)),torch.from_numpy(y))


@torch.no_grad()
def read_metrics(module,model,data):
    stats=module.check_metrics(model,data)
    q,k,y=data
    raw=model(q,k)
    m=y*(raw[...,1]-raw[...,0])
    stats["separate_quartets"]=int((m.reshape(-1,4,4)>1e-9).all(-1).sum())
    return stats


def main(output, seal, base_path):
    work=Path(__file__).resolve().parent
    lock_path=work/"lock.json"
    plan_path=work/"protocol.json"
    lock=json.loads(lock_path.read_bytes())
    assert digest(plan_path)==lock["protocol_sha256"] and digest(Path(__file__))==lock["code_sha256"]
    module=load_base(base_path,lock["matched_reader_source_sha256"])
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan=json.loads(plan_path.read_bytes())
    width=plan["base_width"]
    models=[]
    records=[]
    times=[]
    for seed in plan["seeds"]:
        train=raw(seed,1,plan["fit_groups"],"familiar",width)
        dev=raw(seed,2,plan["dev_groups"],"familiar",width)
        init=module.state_digest(module.Reader(plan["feature_width"],plan["head_width"],module.ARMS["affine"],False,seed+211).state_dict())
        for scope in SCOPES:
            fitting,validation=features(scope,train),features(scope,dev)
            for arm in HEADS:
                model,selected,timing=module.fit(plan,seed,scope,arm,False,fitting,validation,init)
                models.append(model)
                records.append(selected)
                times.append(timing)
    with seal.open("x") as handle:
        handle.write(json.dumps(records,sort_keys=True,indent=2)+"\n")
    sealed=json.loads(seal.read_bytes())
    results=[]
    for record,model in zip(sealed,models):
        seed,scope,arm=(record[x] for x in ("seed","lane","head"))
        assert record["state_sha256"]==module.state_digest(model.state_dict())
        for block,subspace in ((3,"familiar"),(4,"unseen_dimensions")):
            data=raw(seed,block,plan["sealed_groups"],subspace,width)
            scores=read_metrics(module,model,features(scope,data))
            if scope=="opaque":
                assert scores["strict_quartets"]==0 and 2*scores["views_correct"]<=16*plan["sealed_groups"]
            if scope=="concatenated" and arm=="affine":
                assert scores["strict_quartets"]==0
            misplaced=None
            if scope=="anchored":
                misplaced=read_metrics(module,model,features(scope,data,wrong=True))
            results.append(dict(seed=seed,scope=scope,head=arm,subspace=subspace,score=scores,wrong=misplaced))
    summaries=[]
    for scope,arm,subspace in product(SCOPES,HEADS,("familiar","unseen_dimensions")):
        cells=[x for x in results if (x["scope"],x["head"],x["subspace"])==(scope,arm,subspace)]
        vals=[x["score"]["strict_quartets"]/plan["sealed_groups"] for x in cells]
        summaries.append(dict(scope=scope,head=arm,subspace=subspace,joint=vals,
                              median_joint=median(vals),
                              median_nll=median(x["score"]["nll"] for x in cells)))
    primary=[x for x in summaries if x["scope"]=="anchored" and x["head"]=="affine"]
    decision=all(s["median_joint"]>=.95 and sum(value>=.95 for value in s["joint"])>=5 for s in primary)
    with output.open("x") as handle:
        handle.write(json.dumps(dict(selection_sha256=digest(seal),lock_sha256=digest(lock_path),
                                     results=results,summaries=summaries,primary_gate=decision,training_seconds=times),
                                sort_keys=True,indent=2)+"\n")
    print(json.dumps(dict(primary=decision,summaries=summaries),sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("selection",type=Path)
    parser.add_argument("matched_reader",type=Path)
    args=parser.parse_args()
    main(args.output,args.selection,args.matched_reader)
