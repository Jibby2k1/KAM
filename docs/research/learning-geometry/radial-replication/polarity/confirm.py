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
def run(seed):
 bits=np.random.default_rng(seed+63000).choice([-1.,1.],size=vv.shape)
 results=[]
 for dataset in (train,(xx,bits,bits[idx])):
  m.train=dataset
  results.append([assess(m.fit(seed,split),split) for split in (False,True)])
 p=m.init(seed)
 np.savez('replay%d.npz'%seed,z=results,pos=p[2]@p[3]>0)
if __name__=='__main__':
 import sys
 for seed in range(930+int(sys.argv[1]),962,4):run(seed)
