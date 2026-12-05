"""Causal two-state mixture of fixed local and cache-heavy next-byte experts."""
import itertools

import numpy as np
from scipy.special import logsumexp

WIDTH=128


def switching(local,heavy,p01,p10,initial,width=WIDTH):
    left=local.reshape(-1,width)
    right=heavy.reshape(-1,width)
    weight=np.full(len(left),initial)
    tape=np.empty_like(left)
    nll=np.empty_like(left)
    for i in range(width):
        tape[:,i]=weight
        likelihood=(1-weight)*left[:,i]+weight*right[:,i]
        nll[:,i]=-np.log(likelihood)
        posterior=weight*right[:,i]/likelihood
        weight=p01+(1-p01-p10)*posterior
    return nll.ravel(),tape.ravel()


def log_forward(local,heavy,p01,p10,initial):
    # Independent unnormalized forward recurrence, never dividing by the
    # predictive likelihood until the comparison with the scalar filter.
    left=np.stack((local,heavy),axis=-1)
    j=np.log([1-initial,initial])
    transition=np.log([[1-p01,p01],[p10,1-p10]])
    for row in left:
        j=logsumexp((j+np.log(row))[:,None]+transition,axis=0)
    return -float(logsumexp(j))


def fixture():
    a,b=.04,.10
    p=a/(a+b)
    c=np.array([.07,.64,.33,.15])
    m=np.array([.50,.21,.45,.28])
    values,weights=switching(c,m,a,b,p,width=4)
    expectation=0.
    for path in itertools.product((0,1),repeat=4):
        mass=p if path[0] else 1-p
        for i,z in enumerate(path):
            mass*=m[i] if z==1 else c[i]
            if i+1<len(path):
                mass*=((1-a,a),(b,1-b))[z][path[i+1]]
        expectation+=mass
    np.testing.assert_allclose(values.sum(),-np.log(expectation),atol=1e-12)
    np.testing.assert_allclose(values.sum(),log_forward(c,m,a,b,p),atol=1e-12)
    altered=m.copy()
    altered[-2:]=[.9,.005]
    output,weight_edit=switching(c,altered,a,b,p,width=4)
    np.testing.assert_array_equal(weights[:3],weight_edit[:3])
    np.testing.assert_array_equal(values[:2],output[:2])
    assert min(weights)>=a and max(weights)<=1-b
    return {"enumerated_paths":16,"log_domain_agreement":True,
            "future_edits_leave_earlier_trust_unchanged":True}
