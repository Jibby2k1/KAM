"""Cross-group periodic Gaussian potentials on [-1,1]."""
import numpy as np
from math import pi,exp,sqrt,log
widths={'fine':(1/12,120),'coarse':(1/3,30)}
period=8.
def precision(sigma,k):
    # Images at distances >= 8j-2, j=1,... . Both tails are decreasing, with decreasing ratios.
    # A common bound at the widest scale avoids underflow at the fine width.
    assert sigma<=1/3
    wrap=2*exp(-6**2/(4/9))/(1-exp(-(14**2-6**2)/(4/9)))
    a=(2*pi*sigma/period)**2
    first=exp(-a*(k+1)**2)
    ratio=exp(-a*(2*k+3))
    trunc=4*sqrt(pi)*sigma/period*first/(1-ratio)
    return wrap,trunc
def cross(s,group,sigma,k):
    assert len(s)==len(group) and s.ndim==1 and np.max(abs(s))<=1.+1e-12
    unique,g,count=np.unique(group,return_inverse=True,return_counts=True)
    g=g.reshape(-1)
    pairs=int(len(g)**2-count@count)
    assert pairs>0
    order=np.argsort(g,kind='stable')
    offsets=np.cumsum(count)-count
    a=(2*pi*sigma/period)**2
    harmonic=np.arange(1,k+1)
    # A degree-k recurrence holds one array of complex features. Index rows in source order.
    unit=np.exp(2j*pi/period*s[order])
    powers=np.empty((len(s),k),dtype=np.complex128)
    powers[:]=unit[:,None]
    np.multiply.accumulate(powers,axis=1,out=powers)
    grouped=np.add.reduceat(powers,offsets,axis=0)
    x=abs(grouped.sum(0))**2-(abs(grouped)**2).sum(0)
    coeff=2*sqrt(pi)*sigma/period
    val=coeff*(1.+2*float(x@np.exp(-a*harmonic**2))/pairs)
    assert 0<val<=1+1e-12
    return -log(min(1.,val)),pairs
def direct(s,group,sigma):
    ii,jj=np.where(group[:,None]!=group[None])
    return -log(float(np.exp(-((s[ii]-s[jj])/(2*sigma))**2).mean()))
def stats(s,group):
    n=min(len(s),173)
    subset=np.linspace(0,len(s)-1,n,dtype=int)
    assert len(set(group[subset]))>1
    result=dict(bias=float(s.mean()),absbias=float(abs(s.mean())),moment=float(s@s/len(s)))
    errors=[]
    for tag,(sigma,k) in widths.items():
        error=abs(cross(s[subset],group[subset],sigma,k)[0]-direct(s[subset],group[subset],sigma))
        assert error<1e-10,error
        result['H_'+tag],result['pairs']=cross(s,group,sigma,k)
        result['A_'+tag]=float(np.exp(-.5*(s/sigma)**2).mean())
        errors.append(error)
    return result,max(errors)
def tests():
    rng=np.random.default_rng(65401)
    for tag,(sigma,k) in widths.items():
        wrap,trunc=precision(sigma,k)
        print('sigma',sigma,'upper bounds on kernel error, images and truncation',wrap,trunc)
        assert wrap+trunc<1e-26
        diff=np.linspace(-2,2,2001)
        f=np.arange(1,k+1)*2*pi/period
        est=2*sqrt(pi)*sigma/period*(1+2*np.cos(diff[:,None]*f)@np.exp(-(sigma*f)**2))
        assert np.max(abs(est-np.exp(-.25*(diff/sigma)**2)))<1e-13
        for n in (33,103,371):
            g=rng.integers(0,8,n)
            for s in (rng.uniform(-1,1,n),np.ones(n),np.linspace(-1,1,n),rng.normal(0,.06,n).clip(-1,1)):
                h,m=cross(s,g,sigma,k)
                assert abs(h-direct(s,g,sigma))<1e-11
                assert m==np.count_nonzero(g[:,None]!=g[None])
    # All four examples have the same observed middle class. The other classes move.
    v=np.array([2.,1.,0.])/3
    bad=np.tile([.75,.2,.05],(4,1))
    good=np.array([[.15,.8,.05],[.05,.8,.15]]*2)
    results=[]
    for name,p in [('biased',bad),('centered',good)]:
        out,err=stats(v[1]-p@v,np.arange(4))
        out['nll']=-np.log(p[:,1]).mean()
        results.append(out)
        print(name,out)
    b,g=results
    assert b['nll']>g['nll'] and abs(g['bias'])<1e-12
    for tag in widths:
        assert b['H_'+tag]<g['H_'+tag] and b['A_'+tag]<g['A_'+tag]
    print('Synthetic verification passed.')
if __name__=='__main__':tests()
