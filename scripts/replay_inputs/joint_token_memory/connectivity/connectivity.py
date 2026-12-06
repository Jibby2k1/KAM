"""Measure full-space connected-component merges and compare geometry nulls."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
import torch

from angular import axes,project,transform
from complement_model import Decoder
from prepare import TARGETS,sha_file
from score_joint import signature
from train import SEEDS,inputs,read,write

SKIP=(0,256,1024)
STEPPED=np.linspace(0.,2.,101)


def connectivity(x):
    n=len(x)
    d=cdist(x,x)
    eps=1e-12
    # Sparse MST interprets zero as a missing edge. Identical positions merge first.
    np.fill_diagonal(d,np.inf)
    d=np.maximum(d,eps)
    tree=minimum_spanning_tree(csr_matrix(d)).tocoo()
    edges=sorted(zip(tree.data,tree.row,tree.col,strict=True))
    assert len(edges)==n-1
    parent=list(range(n))
    sizes=[1]*n
    largest=1
    trace=[]

    def root(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x

    for time,i,j in edges:
        a,b=root(i),root(j)
        assert a!=b
        if sizes[a]<sizes[b]:
            a,b=b,a
        parent[b]=a
        sizes[a]+=sizes[b]
        largest=max(largest,sizes[a])
        trace.append((float(time),largest))
    merged=np.asarray(trace)
    t90=float(merged[np.argmax(merged[:,1]>=.9*n),0])
    mid=float(np.median(merged[:,0]))
    assert mid>np.finfo(float).tiny
    components=np.r_[1.,merged[:,1]]
    return dict(t90=t90,median_merge=mid,spacing_ratio=t90/mid,
                profile=(components[np.searchsorted(merged[:,0],STEPPED,side="right")]/n).tolist())


def covariance_control(rows, rng):
    mean=rows.mean(0)
    centered=rows-mean
    _, singular, basis=np.linalg.svd(centered,full_matrices=False)
    noise=rng.normal(size=(len(rows),rows.shape[1]))
    q=np.linalg.qr(noise-noise.mean(0),mode="reduced")[0]
    return (q*singular)@basis+mean


def metrics(x,rng):
    regular=connectivity(x)
    small=connectivity((x-x.mean(0))@axes(x)[2])
    cr=x-x.mean(0)
    matrix=cr.T@cr
    ref=np.linalg.eigvalsh(matrix)
    sphere,ellipsoid,mismatch=[],[],[]
    for _ in range(31):
        y=covariance_control(x,rng)
        c=y-y.mean(0)
        np.testing.assert_allclose(c.T@c,matrix,rtol=0,atol=2e-11)
        np.testing.assert_allclose(y.mean(0),x.mean(0),rtol=0,atol=2e-13)
        ellipsoid.append(connectivity(y))
        u=transform(y,"direction")
        sphere.append(connectivity(u))
        z=u-u.mean(0)
        spec=np.linalg.eigvalsh(z.T@z)
        mismatch.append([np.abs(spec/spec.sum()-ref/ref.sum()).sum(),
                         np.linalg.norm(u.mean(0))-np.linalg.norm(x.mean(0))])
    return dict(full=regular,projected=small,
        gaussian_null_ratio=[r["spacing_ratio"] for r in ellipsoid],
        spherical_null_ratio=[r["spacing_ratio"] for r in sphere],
        sphere_spectrum_error_and_mean_shift=mismatch)


def run(root, prior, arm, seed):
    seal=root/"SEALED.json"
    assert signature(root,prior)==read(seal)
    probe=root/"geometry"/"CONNECTIVITY.md"
    source=inputs(prior/"tape",prior/"bank","test",torch.device("cpu"))
    rows=np.random.default_rng(625001).permutation(len(source[0]))[:32]
    raw=source[0][rows]
    rng=np.random.default_rng(44921)
    index=np.concatenate([b*TARGETS+np.sort(rng.choice(TARGETS,8,replace=False))
                          for b in range(len(raw))])
    assert len(set(source[2][rows]))==32
    net=Decoder(arm,seed).eval()
    proof=read(root/"runs"/f"{seed}-{arm}.json")
    stats={}
    for step in SKIP:
        ckpt=root/"runs"/f"{seed}-{arm}-{step}.pt"
        assert sha_file(ckpt)==proof["ages"][str(step)]["sha256"]
        net.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True))
        mats=[project(net,raw[i:i+4].long()) for i in range(0,len(raw),4)]
        stats[str(step)]={k:metrics(transform(np.concatenate([r[k] for r in mats])[index],"direction"),
                                   np.random.default_rng(205995)) for k in ("query","key")}
    output=root/"geometry"/"connectivity"
    output.mkdir(exist_ok=True)
    write(output/f"{seed}-{arm}.json",dict(arm=arm,seed=seed,cohort=32,points=len(index),ages=stats,
         thresholds=STEPPED.tolist(),seal=sha_file(seal),protocol=sha_file(probe)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("arm",choices=("dot","wider_lexical"))
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.arm,a.seed)
