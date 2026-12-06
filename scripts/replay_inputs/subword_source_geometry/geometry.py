"""Across-age retrieval geometry intersected with an emitted-token null."""
import argparse
from pathlib import Path

import numpy as np
import torch

from model import HISTORY
from prepare import TARGETS, WINDOW, sha_file
from train import AGES, SEEDS, inputs, read, write


def sample(rows,bank,hosts):
    raw=rows.cpu().numpy()
    b=bank.cpu().numpy()
    loc,k=np.moveaxis(b,-1,0)
    t=np.arange(WINDOW-TARGETS,WINDOW)
    emitted=raw[np.arange(len(raw))[:,None,None],loc]
    correct=emitted==raw[:,-TARGETS:,None]
    far=(k>0)&(loc>=HISTORY)&(t[None,:,None]-loc>128)
    yes=(correct&far)
    no=(~correct&far)
    paired=yes.any(2)&no.any(2)
    used=set()
    selected=[]
    rnd=np.random.default_rng(226954)
    for row in rnd.permutation(len(raw)):
        if hosts[row] in used or not paired[row].any():
            continue
        j=int(rnd.choice(np.flatnonzero(paired[row])))
        u,v=[int(x[row,j].argmax()) for x in (yes,no)]
        chosen=np.array([u,v])
        selected.append((emitted[row,j,chosen],loc[row,j,chosen,None]+np.arange(-HISTORY,0),
                         raw[row],hosts[row]))
        used.add(hosts[row])
        if len(selected)==256:
            break
    assert len(selected)>=128
    values=np.stack([a for a,_,_,_ in selected])
    prefix=np.stack([row[loc] for _,loc,row,_ in selected])
    return values,prefix


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def representation(table,values,prefix):
    x=normalized(table[prefix].mean(2))
    v=normalized(table[values])
    return x,(x*v).sum(-1)


def score(x,z,values,age,basis,offset,shuffles):
    h=x.reshape(-1,x.shape[-1])
    p=(h-offset)@basis
    emitted=values.ravel()
    query=np.repeat(np.arange(len(x)),2)
    labels=np.tile([1,0],len(x))
    pool=(emitted[:,None]==emitted[None,:])&(query[:,None]!=query[None,:])
    has=pool.any(1)
    assert has.any()
    perm=labels[None,:]^np.repeat(shuffles,2,axis=1)
    result={}
    for name,a in (("full",h),("projected",p)):
        r=np.square(a).sum(1)
        distance=r[:,None]+r[None,:]-2*(a@a.T)
        near=np.where(pool,distance,np.inf).argmin(1)[has]
        matched=(labels[has]==labels[near]).mean()
        null=(perm[:,has]==perm[:,near]).mean(1)
        result[name]=dict(agreement=float(matched),null=np.quantile(null,[.025,.975]).tolist(),
                          eligible=int(has.sum()))
    s=np.linalg.svd(h-h.mean(0),compute_uv=False)
    energies=np.square(s)
    eff=float(energies.sum()**2/np.square(energies).sum())
    return dict(age=age,margin=float((z[:,0]-z[:,1]).mean()),effective_dimension=eff,
                projection=p.reshape(-1,2,2).tolist(),neighbor=result)


def run(root,seed):
    locked=read(root/"run"/"SEALED.json")
    assert locked["tape"]==sha_file(root/"tape"/"receipt.json")
    fixed=inputs(root/"tape",root/"bank","test",torch.device("cpu"))
    values,contexts=sample(*fixed)
    inp=root/"run"/f"fit-{seed}-source.json"
    assert sha_file(inp)==locked["fit"][inp.name]
    parent=read(inp)
    saved={}
    for age in AGES:
        p=root/"run"/f"{seed}-source-{age}.pt"
        assert sha_file(p)==parent["trace"][str(age)]["sha256"]
        data=torch.load(p,map_location="cpu",weights_only=True)
        saved[age]=representation(data["embed.weight"].float().numpy(),values,contexts)
    final=saved[AGES[-1]][0].reshape(2*len(values),-1)
    center=final.mean(0)
    _,s,v=np.linalg.svd(final-center,full_matrices=False)
    print_fraction=float(np.sum(s[:2]**2)/np.sum(s**2))
    rng=np.random.default_rng(220057)
    shuffles=rng.integers(0,2,size=(400,len(values)),dtype=np.int8)
    analysis={str(a):score(x,y,values,a,v[:2].T,center,shuffles) for a,(x,y) in saved.items()}
    write(root/"run"/f"geometry-{seed}.json",dict(seed=seed,pairs=len(values),pca_fraction=print_fraction,
          seal=sha_file(root/"run"/"SEALED.json"),ages=analysis))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.root,a.seed)
