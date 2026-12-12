"""Prefix reader. The target lookup is used to gather probabilities only."""
from pathlib import Path
import hashlib,numpy as np

def fields(x):
    n,w=x.shape
    assert w==129 and x.min()>=0 and x.max()<2046
    T=w-1
    tri=np.tri(T,k=-1,dtype=bool)
    b,t,j=np.nonzero(tri[None,:,:]&(x[:,:T,None]==x[:,None,:T]))
    flat=b*T+t
    assert np.all(j<t)
    count=np.bincount(flat,minlength=n*T)
    offset=np.cumsum(count)-count
    m=count[flat]
    r=np.arange(len(j))
    order=r-offset[flat]
    other=offset[flat]+(order+m//2)%m
    assert np.all(flat[other]==flat)
    lengths=np.ones_like(j)
    for k in range(1,4):
        lengths+=((lengths==k)&(j>=k)&(x[b,np.maximum(t-k,0)]==x[b,np.maximum(j-k,0)]))
    best=np.zeros(n*T,dtype=int)
    np.maximum.at(best,flat,lengths)
    winner=lengths==best[flat]
    shift=(j+t//2)%t
    def mass(slot,mask):
        num=np.bincount(flat,weights=mask*(x[b,slot+1]==x[b,t+1]),minlength=n*T)
        den=np.bincount(flat,weights=mask,minlength=n*T)
        return num/np.maximum(1.,den)
    all_matches=np.ones_like(winner)
    return np.stack((mass(j,all_matches),mass(j,winner),mass(j[other],winner),
                     .5*(mass(shift,all_matches)+mass(shift,winner)),best),axis=1).reshape(n,T,5).astype(np.float32)

def generate(f):
    x=np.load(f+'.npy',allow_pickle=False)
    z=np.concatenate([fields(x[i:i+256]) for i in range(0,len(x),256)])
    assert z.shape==(len(x),128,5) and np.isfinite(z).all() and (z>=0).all()
    assert (z[:,:,:4]<=1).all() and np.all((z[:,:,4]==0)<=np.all(z[:,:,:4]==0,axis=-1))
    p=Path('cache_'+f+'.npy')
    if p.exists():np.testing.assert_array_equal(np.load(p),z)
    else:np.save(p,z)
    print(f,len(x),hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    for f in ('held','joss','fit'):generate(f)
