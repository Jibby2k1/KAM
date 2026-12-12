"""Generated test of the calibrated gap injection and group reducer."""
import numpy as np
from gap_core import intervene,evaluate
from gap_reduce import combine

def test():
    rng=np.random.default_rng(13248)
    groups=np.arange(4096)%32
    z=rng.normal(size=len(groups))
    x=rng.normal(size=(len(z),6))
    eligible=np.arange(len(z))%20!=0
    y=rng.random(len(z))<1/(1+np.exp(-(z+x[:,2]-x[:,3])))
    beta=[.2,.15,0.,0.,0.,0.,0.,0.,.8]
    params=dict(base=dict(stats=dict(mean=[0.]*19,scale=[1.]*19)),center=.13,scale=.65,
                fits={'gap':dict(beta=beta,strength=.75,risks=[4,3,2,1,2])})
    rows=[]
    for seed in (1,2,3):
        w,m,c=intervene(z,x,groups,eligible,params)
        raw=(x[:,2]-x[:,3]-.13)/.65
        np.testing.assert_allclose(w['gap'][eligible],(z+.75*np.clip(.2+.15*z+.8*raw,-8.,8.))[eligible],atol=1e-12)
        assert m.sum()>.95*eligible.sum()
        result=evaluate(w,y,eligible,rng.random(len(z)),groups,m)
        rows.append(dict(**result,clipped=c,support_error=0.,drift=0.,placeholder_rows=1,
                  concentration=dict.fromkeys(('gap','kl','tilt','bound'),[0.]*32)))
    result=combine(rows)
    assert all(p['consistent'] for p in result['gap_over'].values())
    print('Generated',len(z),'positions,',int(m.sum()),'permuted, max error',result['max_binary_error'])
    beta[-1]=20.
    w,m,c=intervene(z,x,groups,eligible,params)
    assert c['gap']>0
    tail=evaluate(w,y,eligible,rng.random(len(z)),groups,m)
    print('Clipped',c['gap'],'positions, max error',tail['binary_error'])

if __name__=='__main__':test()
