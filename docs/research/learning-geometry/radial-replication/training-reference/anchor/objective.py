"""Fixed-count posterior gradient and matched cyclic displacement."""
import torch as t
from torch.nn import functional as F


def weight(nll,logcount,policy):
    assert policy in ('direct','rolled') and logcount.shape==nll.shape
    log_odds=-nll.detach().double()-logcount.detach().double()
    r=(1+t.sigmoid(log_odds))/2
    return r.roll(1,0) if policy=='rolled' else r


def objective(logits,y,logcount,policy):
    nll=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').reshape_as(y)
    r=weight(nll,logcount,policy)
    return (nll*r).mean(),nll.detach().mean(),r


@t.no_grad()
def probe_weights(m,probe,stream,policy):
    from calibration import forward
    n=len(stream[0])//2
    assert n>=16
    w,a,logcount=[t.cat([s[:16],s[n:n+16]]) for s in (stream[0],stream[1],stream[-1])]
    z=forward(m,probe,w,a)[1]
    _,_,r=objective(z,w[:,1:],logcount,policy)
    return t.stack((r.mean(),r.std(unbiased=False)))
