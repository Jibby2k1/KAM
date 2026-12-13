"""Bracket the optimal neural probability weight. Each row is one target."""
import numpy as np
def optimize(lp,lc):
    p,c=np.exp(np.stack([lp,lc]).astype(np.float64)).reshape(2,-1)
    assert np.isfinite([p,c]).all() and min(p.min(),c.min())>0
    def evaluate(x):
        v=x*p+(1-x)*c
        return -np.log(v).mean(),((c-p)/v).mean()
    a,b=0.,1.
    if evaluate(a)[1]>=0:b=a
    elif evaluate(b)[1]<=0:a=b
    else:
        for _ in range(44):
            m=(a+b)/2
            if evaluate(m)[1]<0:a=m
            else:b=m
    la,da=evaluate(a);lb,db=evaluate(b)
    lo=min(la,lb)-(b-a)*max(abs(da),abs(db))
    assert a==b or da<=0<=db
    opt=a if la<=lb else b
    hi=min(la,lb)
    assert hi-lo<1e-10 and np.isfinite([da,db,lo,hi]).all()
    return np.array([opt,lo,hi,a,b,la,lb,da,db])
if __name__=='__main__':
    for y in [0,.2,.3,.5,.8,1]:
        p=np.array([.8]*round(y*100)+[.2]*round((1-y)*100))
        v=optimize(np.log(p),np.log(1-p))
        x=np.clip((y-.2)/.6,0,1)
        np.testing.assert_allclose(v[0],x,atol=1e-12)
        assert v[1]-1e-13<=-np.log(x*p+(1-x)*(1-p)).mean()<=v[2]+1e-13
    assert optimize(np.zeros(20),np.zeros(20))[0]==0
    print('Endpoint, tie, analytic interior optimum and tangent bracket checks passed.')
