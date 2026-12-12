"""Fixed input interventions and exact binary information accounting."""
import numpy as np
from coalition import features

CONTROLS=('zero','reverse','sham')
ARMS=('gap',*CONTROLS)


def assign(z,g,eligible):
    bins=np.minimum((20*np.exp(-np.logaddexp(0,-z))).astype(int),19)
    rng=np.random.default_rng(34823)
    donor=np.arange(len(z))
    for b in range(20):
        i=rng.permutation(np.flatnonzero(eligible&(bins==b)))
        if len(i):
            order=i[np.argsort(g[i],kind='stable')]
            maxgroup=np.unique(g[i],return_counts=True)[1].max()
            if 2*maxgroup<=len(i):
                donor[order]=np.roll(order,maxgroup)
    moved=donor!=np.arange(len(z))
    assert np.all(g[moved]!=g[donor[moved]]) and np.array_equal(bins,bins[donor])
    assert np.array_equal(np.sort(donor),np.arange(len(z))) and not moved[~eligible].any()
    return donor,moved


def intervene(z,x,g,eligible,params):
    design=features(z,x,params)
    fit=params['fits']['gap']
    beta=np.asarray(fit['beta'])
    assert beta.shape==(9,) and fit['strength']==.25*fit['risks'].index(min(fit['risks']))
    spline=design[:,:8]@beta[:8]
    u=design[:,14]
    donor,moved=assign(z,g,eligible)
    versions={'gap':u,'zero':np.zeros_like(u),'reverse':-u,'sham':u[donor]}
    logits={}
    clipped={}
    for k,w in versions.items():
        shift=spline+beta[-1]*w
        clipped[k]=int(np.sum(eligible&(np.abs(shift)>8)))
        logits[k]=np.where(eligible,z+fit['strength']*np.clip(shift,-8,8),0.)
        assert np.isfinite(logits[k]).all()
    return logits,moved,clipped


def evaluate(logits,hit,eligible,conditional_nll,group,moved):
    masks={'all':np.ones_like(hit),'eligible':eligible,'hit':hit,'miss':~hit,
           'eligible_hit':hit&eligible,'eligible_miss':(~hit)&eligible,'assigned':moved}
    n=int(group.max())+1
    def grouped(v):
        return np.bincount(group,weights=v,minlength=n).tolist()
    counts={k:np.bincount(group[mask],minlength=n).tolist() for k,mask in masks.items()}
    event={k:np.where(eligible,np.logaddexp(0,np.where(hit,-z,z)),0.) for k,z in logits.items()}
    token={k:t+conditional_nll for k,t in event.items()}
    assert all(np.isfinite(t).all() and np.all(t>=-1e-10) for t in token.values())
    terms={}
    worst=0.
    for k in CONTROLS:
        old=logits[k]; new=logits['gap']
        m=np.exp(-np.logaddexp(0,-old))
        d=new-old
        alignment=(hit-m)*d
        cost=m*(np.logaddexp(0,-new)-np.logaddexp(0,-old))+(1-m)*(np.logaddexp(0,new)-np.logaddexp(0,old))
        gain=token[k]-token['gap']
        assert cost.min()>-1e-12
        worst=max(worst,float(np.max(np.abs(gain-alignment+cost))))
        terms[k]={a:{key:grouped(v*mask) for key,v in [('gain',gain),('alignment',alignment),('kl',cost)]}
                  for a,mask in masks.items()}
    assert worst<1e-10
    losses={k:{'token':grouped(v),'event':grouped(event[k]),'hit':grouped(v*hit),'miss':grouped(v*~hit)}
            for k,v in token.items()}
    return dict(counts=counts,terms=terms,losses=losses,binary_error=worst)
