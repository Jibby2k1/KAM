"""Orthogonal Procrustes on fixed development activations. No outcome dependence."""
import numpy as np
import torch as t
from base import first, inp


def derangement(n):
    assert n>=2
    rng=np.random.Generator(np.random.PCG64(50817))
    while True:
        ids=rng.permutation(n)
        if (ids!=np.arange(n)).all():
            return ids


def procrustes(x,y):
    """Uncentered row vectors, x @ Q maps CC into CS. Reflections allowed."""
    assert x.ndim==y.ndim==2 and x.shape==y.shape and x.dtype==y.dtype==t.float64
    d=x.size(1)
    cross=(x.T@y).cpu().numpy()
    assert np.isfinite(cross).all()
    u,s,vh=np.linalg.svd(cross,full_matrices=False)
    assert s[-1]>d*np.finfo(np.float64).eps*s[0]
    q=u@vh
    np.testing.assert_allclose(q.T@q,np.eye(d),atol=1e-11,rtol=0)
    np.testing.assert_allclose(np.sum(q*cross),s.sum(),atol=1e-10,rtol=1e-11)
    rotation=t.as_tensor(q,device=x.device)
    before=(x-y).square().mean()
    after=(x@rotation-y).square().mean()
    assert after<=before+1e-10
    return rotation,cross,s,t.stack((before,after)).cpu().numpy()


def maps(x,y,split):
    """The last half is excluded from both fits, including the sham permutation."""
    assert x.shape==y.shape and x.ndim==3 and len(x)==2*split
    ids=derangement(split)
    controls=(y[:split],y[:split].index_select(0,t.as_tensor(ids,device=x.device)))
    x_fit=x[:split].flatten(0,1)
    fits=[procrustes(x_fit,z.flatten(0,1)) for z in controls]
    q,cross,sigma,loss=zip(*fits)
    x_test,y_test=x[split:],y[split:]
    mse=lambda a,b:(a-b).square().mean((1,2))
    geometry=t.stack([mse(x_test,y_test),*[mse(x_test@r,y_test) for r in q]])
    for j,r in enumerate(q):
        t.testing.assert_close(mse(y_test@r.T,x_test),geometry[j+1],rtol=1e-11,atol=1e-11)
    return q,dict(rotation=t.stack(q).cpu().numpy(),cross=np.stack(cross),spectrum=np.stack(sigma),
                  fit_loss=np.stack(loss),permutation=ids,geometry=geometry.cpu().numpy())


@t.no_grad()
def fit(pair,dev):
    w,a=dev
    assert len(w)==len(a) and len(w)%2==0
    def collect(m):
        assert m.body[0].patch=='clamp'
        rows=[first(m,x[:,:-1],b,inp(b,b,'L')) for x,b in zip(w.split(32),a.split(32))]
        return t.cat(rows).double()
    return maps(collect(pair[0][0]),collect(pair[1][0]),len(w)//2)


def interventions(own,donor,recipient,q):
    assert recipient in (0,1)
    def transformed(r):
        return (donor.double()@(r.T if recipient==0 else r)).to(own.dtype)
    return own, donor, transformed(q[0]), transformed(q[1])
