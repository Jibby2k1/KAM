import numpy as np
V=2046
def index(q,y):
 keys,f=np.unique(q*V+y,return_counts=True)
 ctx,T=np.unique(keys//V,return_counts=True)
 N=np.add.reduceat(f,np.r_[0,T.cumsum()[:-1]])
 assert N.sum()==y.size
 def lookup(k,v,x):
  j=k.searchsorted(x).clip(max=len(k)-1)
  return np.where(k[j]==x,v[j],0)
 def query(x,t,p):
  count=lookup(keys,f,x*V+t)
  n=lookup(ctx,N,x)
  u=lookup(ctx,T,x)
  return np.where(n,(count+u*p)/np.maximum(n+u,1),p),n,count
 return query
def build(w,panels):
 y=w[:,1:]
 prior=np.bincount(y.ravel(),minlength=V)+.5
 prior/=prior.sum()
 one=index(w[:,:-1],y)
 two=index(w[:,:-2]*V+w[:,1:-1],y[:,1:])
 out=[]
 for x in panels:
  a=x[:,1:]
  p,n,h=one(x[:,:-1],a,prior[a])
  p[:,1:],n[:,1:],h[:,1:]=two(x[:,:-2]*V+x[:,1:-1],a[:,1:],p[:,1:])
  bins=np.searchsorted([0,1,7,31],n)
  bins[:,0]=5
  seen=(h>0).astype(int);seen[:,0]=2
  assert np.all((p>0)&(p<=1))
  out.append((-np.log(p),bins,seen))
 return out
def aggregate(ref,nll):
 base,bins,seen=ref
 delta=base-nll
 d=np.expm1(delta)
 mix=np.log(2)-np.logaddexp(-base,-nll)
 np.testing.assert_allclose(base-mix,np.log1p(.5*d),atol=1e-11,rtol=1e-11)
 direct=-np.log((np.exp(-base)+np.exp(-nll))*.5)
 np.testing.assert_allclose(direct,mix,atol=1e-12,rtol=1e-12)
 v=np.stack([np.ones_like(base),base,nll,mix,d,d*d,base-mix,nll-mix],-1)
 block=v.reshape(-1,4800,8)
 sums=block.sum(1)
 maxima=block[:,:,4:].max(1)
 groups=np.stack([v[bins==i].sum(0) for i in range(6)]+[v[seen==i].sum(0) for i in range(3)])
 assert all(np.isfinite(r).all() for r in (sums,maxima,groups))
 return sums,maxima,groups
