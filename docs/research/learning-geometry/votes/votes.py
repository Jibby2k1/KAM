"""Small NumPy reference for three-vote logit and probability updates.

Inputs are the frozen reader's probabilities and three retrieved continuation
IDs per eligible query. No target is needed until evaluating the update.
"""
import numpy as np

def votes(p,ids):
    p=np.asarray(p,dtype=float)
    ids=np.asarray(ids)
    if p.ndim!=2 or ids.shape!=(len(p),3) or not np.issubdtype(ids.dtype,np.integer):
        raise ValueError("Expected a probability matrix and three IDs per row")
    if not (np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1,atol=1e-10,rtol=0)):
        raise ValueError("Need strictly positive probability rows summing to one")
    if (ids<0).any() or (ids>=p.shape[1]).any():raise ValueError("Invalid vote")
    v=np.zeros_like(p)
    np.add.at(v,(np.arange(len(p))[:,None],ids),1/3)
    return v

def forecast(p,ids,strength,alpha):
    """Return full distributions, including a mass-matched comparison."""
    p=np.asarray(p,dtype=float)
    v=votes(p,ids)
    a=np.broadcast_to(np.asarray(strength,dtype=float),(len(p),))[:,None]
    b=np.broadcast_to(np.asarray(alpha,dtype=float),(len(p),))[:,None]
    if not (np.isfinite(a).all() and (b>=0).all() and (b<1).all()):
        raise ValueError("Invalid strength or mixture")
    l=np.log(p)+a*v
    z=np.exp(l-l.max(1,keepdims=True))
    tilt=z/z.sum(1,keepdims=True)
    mix=(1-b)*p+b*v
    pv=p*(v>0)
    flat=(1-b)*p+b*pv/pv.sum(1,keepdims=True)
    return dict(tilt=tilt,mix=mix,flat=flat,half=.5*(mix+tilt))

def responsibility(p,ids,alpha):
    """Fraction of each token's ordinary gradient for a fixed mixture weight."""
    v=votes(p,ids)
    b=np.broadcast_to(np.asarray(alpha,dtype=float),(len(p),))[:,None]
    if not ((b>=0).all() and (b<1).all()):raise ValueError("Invalid mixture")
    return (1-b)*p/((1-b)*p+b*v)

def split(p,q,ids,y):
    """Realized gain in nats, separated into membership and conditional choice."""
    mask=votes(p,ids)>0
    if np.any(mask.all(1)):raise ValueError("Need at least one unvoted token")
    i=np.arange(len(y))
    if len(y)!=len(p) or np.min(y)<0 or np.max(y)>=p.shape[1]:raise ValueError("Invalid targets")
    hit=mask[i,y]
    def group_mass(a):
        return np.where(hit,(a*mask).sum(1),(a*~mask).sum(1))
    membership=np.log(group_mass(q)/group_mass(p))
    full=np.log(q[i,y]/p[i,y])
    return membership,full-membership

if __name__=='__main__':
    p=np.array([[.24,.05,.01,.70],[.12,.51,.22,.15],[.51,.02,.32,.15]])
    ids=np.array([[0,1,2],[1,1,2],[0,0,0]])
    v=votes(p,ids)
    a=3*np.log1p(.15/(.85*.3))
    pred=forecast(p,ids,a,.15)
    np.testing.assert_allclose(pred['tilt'][0],pred['flat'][0])
    np.testing.assert_allclose(pred['mix'][0],[.254,.0925,.0585,.595])
    np.testing.assert_allclose(pred['tilt'][0,2],.0135)
    np.testing.assert_allclose((pred['mix']*(v>0)).sum(1),(pred['flat']*(v>0)).sum(1))
    np.testing.assert_allclose(pred['flat'][2],pred['mix'][2])
    for q in pred.values():
        np.testing.assert_allclose(q.sum(1),1.)
        for y in np.ndindex(4,4,4):
            a1,a2=split(p,q,ids,np.asarray(y))
            np.testing.assert_allclose(a1+a2,np.log(q[np.arange(3),y]/p[np.arange(3),y]),atol=1e-13)
    R=responsibility(p,ids,.15)
    np.testing.assert_allclose(R[v==0],1)
    eps=1.e-5
    def loss(t):return -np.log(.85*p*np.exp(t)+.15*v)
    np.testing.assert_allclose((loss(-eps)-loss(eps))/(2*eps),R,atol=1e-9)
    print('Three vote patterns. Forecasts, mass controls, 64 target triples and gradient checks passed.')
