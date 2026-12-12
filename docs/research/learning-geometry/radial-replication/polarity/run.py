import base as m
from base import np,it,abc
m.rng=np.random.default_rng(73021)
roots=[w for w in m.words(2,144) if w not in set(m.roots)][:12]
tails=[w for w in m.words(3,1728) if w not in set(m.tails.flat)][:192]
assert len(roots)==12 and len(tails)==192
names=np.array([[a+t for t in ts] for a,ts in zip(np.repeat(roots,4),np.array(tails).reshape(-1,4))])
X=np.array([[[abc.index(c)+12*p for p,c in enumerate(a)] for a in (*s,q)] for s in names for q in s])
V=np.array(list(it.product([-1,1],repeat=4)))
Y=V[:,np.arange(len(X))%4].T
sel=np.arange(len(X))%4
def measure(P):
 u,w,b,r=P
 s=((u[X[:,4]].sum(1)[:,None,:])*w[X[:,:4]].sum(2)).sum(2)/np.sqrt(24)
 return evaluate(s,b@r)
def evaluate(s,c):
 a=np.exp(s-s.max(1,keepdims=True));a/=a.sum(1,keepdims=True)
 g=a[np.arange(len(a)),sel]
 z=(a@V.T)*c
 correct=z*Y>0
 assert np.array_equal(correct.all(1),(g>.5)&(c>0))
 mask=s.astype(float);mask[np.arange(len(s)),sel]=-np.inf
 return np.stack([s[np.arange(len(s)),sel]>mask.max(1),correct[:,V.sum(1)==0].mean(1),correct.mean(1),correct.all(1),g,np.full(len(X),c)],1).reshape(12,16,-1).mean(1)
fixed=evaluate((X[:,:4]==X[:,4:]).sum(2),1.)
np.save('fixed.npy',fixed)
orig=m.init
train=m.train
def fit(seed,direction,ind):
 def oriented(seed):
  u,w,b,r=orig(seed)
  return [u,w,b,r if direction*(b@r)>0 else -r]
 m.init=oriented
 m.train=train
 if ind:
  xx,vv,yy=train
  bits=np.random.default_rng(seed+63000).choice([-1.,1.],size=vv.shape)
  idx=(xx[:,:4]==xx[:,4:]).all(-1)
  assert (idx.sum(1)==1).all()
  m.train=(xx,bits,bits[idx])
 return np.stack([measure(oriented(seed)),measure(m.fit(seed,True))])
for seed in range(800,832):
 p=orig(seed)
 z=np.array([[fit(seed,sign,ind) for sign in [1,-1]] for ind in [False,True]])
 np.savez(f'fit{seed}.npz',z=z,pos=p[2]@p[3]>0)
 print(seed,flush=True)
