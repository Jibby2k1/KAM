"""Check the transfer implementation against the independently sealed toy fits."""
import numpy as np

import products as boundary
from solver import sigmoid
from membership import SEEDS
import calibration_source as channel


def verify_products(table):
    z,w,u,designs=channel.encode()
    x=designs['additive']
    truth=sigmoid(z+channel.DELTA*np.sign(z)*w)
    largest=0.
    checked=0
    controls={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        sham=np.random.default_rng(seed+100000)
        def sample(n):
            idx=rng.integers(0,len(z),n)
            return z[idx],x[idx],rng.random(n)<truth[idx],sham.choice((-1.,1.),size=n)
        fit=boundary.train(sample(32768),sample(8192))
        r,shifts,refit=boundary.predict(z,x,np.sign(u),fit)
        for key in ('additive','product'):
            assert np.max(np.abs(shifts[key]))<8.
        controls[seed]={}
        for name,source in table['source'].items():
            weights=np.array([source['weights'][channel.RANGE.index(i)]/8 for i in z])
            actual=sigmoid(z+source['target_delta']*np.sign(z)*w)
            def risk(k):
                return float(weights@channel.ce(actual,r[k]))
            for arm in ('additive','product'):
                reference=source['by_seed'][seed][arm+'_geometry']['risk']
                largest=max(largest,abs(reference-risk(arm)))
                checked+=1
            controls[seed][name]={arm:risk('additive')-risk(arm) for arm in ('product','both','smooth','product_flip')}
    assert largest<1e-9
    return dict(checked=checked,max_risk_difference=largest,gain_over_additive=controls)
