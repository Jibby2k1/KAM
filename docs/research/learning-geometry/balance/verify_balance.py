"""NumPy replay from saved coefficients on a fixed subset of streams.

Check all recovered metrics on eight fixed streams per block, plus a higher
quadrature order check on the same streams. No optimizer reruns.
"""
from pathlib import Path
import argparse
import hashlib
import math

import numpy as np
from reduce_balance import MODELS, AGES, LAWS, OPS

HERE=Path(__file__).resolve().parent

def panel(j,law,order):
    v,w=np.polynomial.legendre.leggauss(order)
    r=(2+.4*v) if j==1 else (1+.5*v)
    a=np.r_[-r,r]
    x,y,h=[z.ravel() for z in np.meshgrid(a,a,[-1.,1.],indexing="ij")]
    if j==2:x,y=x*4,y/4
    w=np.tile(w/4,2)
    weights=np.repeat(np.outer(w,w).ravel(),2)/2
    target=(x*y if law=="bind" else x)+.6*h
    return np.stack([x,y,h]),weights,target

def logits(name,state,xyz):
    x,y,h=xyz
    if name in ("orbit","orbit_quad","post_query","post_quad"):
        geom=np.sqrt(abs(x*y))
        x,y=np.sign(x)*geom,np.sign(y)*geom
    if name=="product":return state@np.stack((np.ones_like(x),x,x*y,h))
    if name=="sufficient":return state@np.stack((np.ones_like(x),x*y,h))
    xmat=np.stack((x,y,h))
    if name=="mlp":
        first=state[:,:1]
        n=7;start=1
    else:
        first=state[:,0:1]+state[:,1:4]@xmat
        n=8;start=4
    if name=="dot":return first
    u=state[:,start:start+3*n].reshape(-1,n,3)
    z=u@xmat
    c=state[:,start+3*n:start+4*n]
    if name=="mlp":z=z+state[:,-7:,None]
    if name in ("quad","orbit_quad","post_quad"):z=(z*.5)**2
    elif name!="affine":z=z/(1+np.exp(-z))
    return first+(z*c[:,:,None]).sum(axis=1)

def metrics(q,xyz,w,target):
    y=1/(1+np.exp(-target))
    b=1/(1+np.exp(-q))
    # Use direct cross-entropy difference with stable log probabilities.
    loss=1000*((y*(np.logaddexp(0.,-q)-np.logaddexp(0.,-target))+
                (1-y)*(np.logaddexp(0.,q)-np.logaddexp(0.,target)))@w)
    xy=xyz[0]*xyz[1]
    ratio=q@(w*xy)/(w@(xy*xy))
    bins=np.minimum((10*b).astype(int),9)
    ece=np.array([sum(abs(np.bincount(idx,weights=w*row,minlength=10))) for row,idx in zip(b-y,bins)])
    return np.stack((loss,ratio,ece,np.sqrt((b-y)**2@w)),axis=1)

def digest(law,block):
    rng=np.random.default_rng([917621,int(law=="linear"),block])
    u=rng.random((256,8,3))*(2/math.sqrt(3))-1/math.sqrt(3)
    h=hashlib.sha256(u.tobytes())
    for _ in range(16):h.update(rng.random((32,256,32,6)).tobytes())
    return h.hexdigest()

def audit(path):
    ix=[0,1,42,81,145,187,230,255]
    replay=np.zeros(4);fine=np.zeros(4)
    n=0
    for law in LAWS:
        p=[panel(j,law,12) for j in range(3)]
        high=[panel(j,law,24) for j in range(3)]
        for block in (0,1):
            expected=digest(law,block)
            for opt in OPS:
                with np.load(path/f"{law}-{opt}-{block}.npz",allow_pickle=False) as f:
                    assert str(f["digest"])==expected
                    ref=f["scores"]
                    for j,k in enumerate(MODELS):
                        weights=f["params_"+k.removeprefix("post_")]
                        for i,age in enumerate(AGES):
                            for panel_id,(x,w,z) in enumerate(p):
                                q=logits(k,weights[i,ix],x)
                                vals=metrics(q,x,w,z)
                                check=ref[j,i,panel_id,ix]
                                delta=np.max(np.abs(vals-check),axis=0)
                                replay=np.maximum(replay,delta)
                                n+=len(ix)
                                if age==512:
                                    x2,w2,z2=high[panel_id]
                                    q2=logits(k,weights[i,ix],x2)
                                    vals2=metrics(q2,x2,w2,z2)
                                    fine=np.maximum(fine,np.max(np.abs(vals2-check),axis=0))
    print("Streams checked per arm per block",len(ix),"metric vectors checked",n)
    print("Order-12 maximum absolute errors, excess mnats, ratio, ECE and probability RMSE",replay)
    print("Order-24 maximum differences at update 512 on same subset",fine)
    assert replay.max()<1e-8
    return replay,fine

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,nargs="?",default=HERE)
    audit(parser.parse_args().folder)
