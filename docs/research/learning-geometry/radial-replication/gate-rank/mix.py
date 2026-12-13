import torch as t
import numpy as np
def decompose(logp,y):
    truth=logp.gather(-1,y[...,None])
    ids=t.arange(logp.shape[-1],device=y.device)
    lead=(logp>truth)|((logp==truth)&(ids<=y[...,None]))
    k=lead.sum(-1).double()
    lr=k.log()
    loghead=logp.masked_fill(~lead,-t.inf).logsumexp(-1)
    nll=-truth[...,0]
    top=nll+loghead-lr
    assert top.min()>=-1e-10 and loghead.max()<=1e-10
    return t.stack((nll,lr,(k==1).double(),1/k,top,-loghead),-1)

def contrast(base,v):
    diff=v-base
    r,l=diff[...,1],diff[...,0]
    flip=(r<0)&(l>0)
    bins=t.stack([flip.double(),l*flip,l*(r>0),l*(r==0),l*((r<0)&~flip)],-1)
    assert (bins[...,1:].sum(-1)-l).abs().max()<1e-12
    return bins.mean(1)
