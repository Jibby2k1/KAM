"""Exact finite H1 persistence for small full Vietoris–Rips complexes."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist,squareform
import torch

from angular import axes,project,transform
from complement_model import Decoder
from connectivity import covariance_control
from prepare import TARGETS,sha_file
from score_joint import signature
from train import SEEDS,inputs,read,write

STEPS=(0,256,1024)
SUBSAMPLE_SEEDS=(637771,637807)
NULL_COUNT=15


def triangles(n):
    return np.asarray([(i,j,k) for k in range(n) for j in range(k) for i in range(j)],dtype=np.int16)


def cycles_from_distances(d,tri):
    n=len(d)
    x,y=np.triu_indices(n,1)
    w=d[x,y]
    edge_order=np.argsort(w,kind="stable")
    parent=list(range(n))
    sizes=[1]*n

    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    basis=np.full((n,n),-1,dtype=np.int32)
    births=[]
    for edge in edge_order:
        i,j=int(x[edge]),int(y[edge])
        a,b=root(i),root(j)
        if a==b:
            basis[i,j]=len(births)
            births.append(float(w[edge]))
        else:
            if sizes[a]<sizes[b]:
                a,b=b,a
            parent[b]=a
            sizes[a]+=sizes[b]
    i,j,k=tri.T
    weights=np.maximum.reduce((d[i,j],d[i,k],d[j,k]))
    ids=np.column_stack((basis[i,j],basis[i,k],basis[j,k]))
    pivots={}
    intervals=[]
    for t in np.argsort(weights,kind="stable"):
        one=0
        for slot in ids[t]:
            if slot>=0:
                one^=1<<int(slot)
        while one:
            q=one.bit_length()-1
            own=pivots.get(q)
            if own is None:
                pivots[q]=one
                born=births[q]
                end=float(weights[t])
                assert end>=born
                if end>born+1e-12:
                    intervals.append((born,end))
                break
            one^=own
    assert len(pivots)==len(births)
    return sorted(intervals,key=lambda v:(v[1]-v[0],v),reverse=True)


def shape(points,tri):
    pair=pdist(points)
    median=float(np.median(pair))
    assert median>0
    bars=cycles_from_distances(squareform(pair),tri)
    return dict(median=median,max_normalized=(bars[0][1]-bars[0][0])/median if bars else 0.,
                intervals=bars)


def metrics(data,rng,tri):
    projected=(data-data.mean(0))@axes(data)[2]
    out=dict(full=shape(data,tri),pca=shape(projected,tri))
    centered=data-data.mean(0)
    target=(centered.T@centered)
    base=np.linalg.eigvalsh(target)
    four=[]
    for _ in range(NULL_COUNT):
        other=covariance_control(data,rng)
        c=other-other.mean(0)
        np.testing.assert_allclose(c.T@c,target,rtol=0,atol=2e-11)
        sphere=transform(other,"direction")
        centered_sphere=sphere-sphere.mean(0)
        normalized=np.linalg.eigvalsh(centered_sphere.T@centered_sphere)
        four.append((shape(other,tri)["max_normalized"],shape(sphere,tri)["max_normalized"],
            np.abs(base/base.sum()-normalized/normalized.sum()).sum(),
            np.linalg.norm(sphere.mean(0))-np.linalg.norm(data.mean(0))))
    out["null"]=four
    return out


def run(root,prior,arm,seed):
    sealed=root/"SEALED.json"
    assert signature(root,prior)==read(sealed)
    probe=inputs(prior/"tape",prior/"bank","test",torch.device("cpu"))
    take=np.random.default_rng(625001).permutation(len(probe[0]))[:32]
    x=probe[0][take]
    assert len(set(probe[2][take]))==32
    samples=[]
    for sample in SUBSAMPLE_SEEDS:
        rng=np.random.default_rng(sample)
        samples.append(np.concatenate([j*TARGETS+np.sort(rng.choice(TARGETS,2,replace=False))
                                       for j in range(len(x))]))
    tri=triangles(64)
    model=Decoder(arm,seed).eval()
    log=read(root/"runs"/f"{seed}-{arm}.json")
    out={}
    for step in STEPS:
        file=root/"runs"/f"{seed}-{arm}-{step}.pt"
        assert sha_file(file)==log["ages"][str(step)]["sha256"]
        model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        states=[project(model,x[i:i+4].long()) for i in range(0,len(x),4)]
        out[str(step)]={}
        for label in ("query","key"):
            raw=np.concatenate([s[label] for s in states])
            out[str(step)][label]=[metrics(transform(raw[idx],"direction"),np.random.default_rng(3617+j),tri)
                                  for j,idx in enumerate(samples)]
    folder=root/"geometry"/"loops"
    folder.mkdir(exist_ok=True)
    write(folder/f"{seed}-{arm}.json",dict(seed=seed,arm=arm,hosts=32,samples=SUBSAMPLE_SEEDS,
        steps=out,seal=sha_file(sealed),protocol=sha_file(root/"geometry"/"LOOPS.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("arm",choices=("dot","wider_lexical"))
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.arm,a.seed)
