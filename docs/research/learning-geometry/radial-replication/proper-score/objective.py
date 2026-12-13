"""Uniform reference scoring with the same smoothing on the target and prediction."""
import math
import torch as t
from torch.nn import functional as F

def objective(logits,y,logcount,policy):
    assert policy in ('proper','hybrid') and y.shape==logcount.shape
    v=logits.shape[-1]
    assert v==2046
    lp=F.log_softmax(logits,dim=-1)
    nll=-lp.gather(-1,y[...,None]).squeeze(-1)
    logsum=t.logaddexp(lp,lp.new_tensor(-math.log(v)))
    proper=-logsum.gather(-1,y[...,None]).squeeze(-1)-logsum.mean(-1)
    loss=proper if policy=='proper' else (proper+nll)*.5
    r=t.sigmoid(math.log(v)-nll.detach().double())
    return loss.mean(),nll.detach().mean(),r

@t.no_grad()
def probe_weights(m,probe,stream,policy):
    from calibration import forward
    n=len(stream[0])//2
    assert n>=16
    w,a,logcount=[t.cat([s[:16],s[n:n+16]]) for s in (stream[0],stream[1],stream[-1])]
    z=forward(m,probe,w,a)[1]
    _,_,r=objective(z,w[:,1:],logcount,policy)
    return t.stack((r.mean(),r.std(unbiased=False)))
