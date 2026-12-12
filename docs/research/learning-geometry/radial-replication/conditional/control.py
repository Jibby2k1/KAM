import fresh as m
import numpy as np,itertools as it
assert len(set(m.roots))==96 and len(set(m.tails.flat))==1536 and len(m.abc)==16
assert not set(m.abc)&set('abcdefghijkl')
names=[s for f in m.sets[64:] for s in f]
X=np.array([[[m.abc.index(c)+16*p for p,c in enumerate(a)] for a in (*s,q)] for s in names for q in s])
V=np.array(list(it.product([-1,1],repeat=4)))
Y=V[:,np.arange(len(X))%4].T
sel=np.arange(len(X))%4
sim=(X[:,:4]==X[:,4:]).sum(2)
assert (sim.argmax(1)==sel).all() and (np.exp(2*sim)@V.T*Y>0).all()
def assess(P,split):
 u,w,b,r=P
 q=u[X[:,4]].sum(1)
 k=w[X[:,:4]].sum(2)
 h=V[None,:,:,None]*b
 if not split:h=k[:,None]+h
 s=((k[:,None] if split else h)*q[:,None,None]).sum(-1)/np.sqrt(24)
 a=np.exp(s-s.max(2,keepdims=True));a/=a.sum(2,keepdims=True)
 z=((h@r)*a).sum(2)
 right=z*Y>0
 g=a[np.arange(len(X)),:,sel]
 other=s.copy();other[np.arange(len(X)),:,sel]=-np.inf
 top=s[np.arange(len(X)),:,sel]>other.max(2)
 if split:assert np.array_equal(right.all(1),(g[:,0]>.5)&(b@r>0))
 xx=np.repeat(X,16,0)
 vv=np.tile(V,(len(X),1))
 zz,ss=m.net(P,xx,vv,Y.ravel(),split)
 np.testing.assert_allclose(z.ravel(),zz,atol=1e-10)
 np.testing.assert_allclose(np.broadcast_to(s,ss.reshape(-1,16,4).shape),ss.reshape(-1,16,4),atol=1e-10)
 return np.stack([top.mean(1),right[:,V.sum(1)==0].mean(1),right.mean(1),right.all(1),g.mean(1),np.full(len(X),b@r)],1).reshape(32,16,-1).mean(1)
train=m.train
xx,vv,yy=train
idx=(xx[:,:4]==xx[:,4:]).all(-1)
assert (idx.sum(1)==1).all() and np.array_equal(vv[idx],yy)
aux=2*(1-((np.arange(len(xx))//8)%2))
rows=np.arange(len(xx))
assert (vv[rows,aux]==-vv[rows,aux+1]).all()
assert not (idx[rows,aux]|idx[rows,aux+1]).any()
target=idx.argmax(1)
partner=target^1
assert np.all(vv[rows,partner]==-yy)
isolated=vv.copy()
isolated[rows,partner]=vv[rows,aux]
positive=vv.copy()
positive[rows,partner]=yy
_,inv=np.unique(xx.reshape(len(xx),-1),axis=0,return_inverse=True)
order=np.argsort(inv)
for arr in [vv,isolated,positive]:
 groups=arr[order].reshape(-1,4,4)
 assert np.all(np.bincount(inv)==4) and (groups.sum(1)==0).all()
 assert all((groups[:,a]!=groups[:,b]).any(1).all() for a,b in it.combinations(range(4),2))
 assert np.array_equal(arr[idx],yy)
d=isolated[~idx].reshape(-1,3)
assert np.all((d*yy[:,None])[order].reshape(-1,4,3).sum(1)==0)
assert np.all(d==vv[rows,aux,None]*np.where(np.arange(4)[None,:]==(aux+1)[:,None],-1,1)[~idx].reshape(-1,3))
def run(seed):
 bits=np.random.default_rng(seed+63000).choice([-1.,1.],size=vv.shape)
 results=[]
 for dataset in (train,(xx,isolated,yy),(xx,positive,yy),(xx,bits,bits[idx])):
  m.train=dataset
  results.append([assess(m.fit(seed,split),split) for split in (False,True)])
 p=m.init(seed)
 np.savez('replay%d.npz'%seed,z=results,pos=p[2]@p[3]>0)
if __name__=='__main__':
 import sys
 for seed in range(1200+int(sys.argv[1]),1232,4):run(seed)
