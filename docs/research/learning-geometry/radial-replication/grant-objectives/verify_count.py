"""Recompute the count-only reference independently on CPU."""
from replay import *
gate()
hashes={p:h for h,p in (r.split() for r in Path('shared.sha256').read_text().splitlines())}
def load(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name]
 return np.load(p)
w=np.concatenate([load(Path('../xradial-scale-v1')/(s+'fit.npy'))[-len(load(Path('../xpiecehold-v1')/(s+'fit-span.npy'))):] for s in ['news','med']]).astype('int64')
assert w.shape==(32768,151)
V=2046
freq=np.bincount(w[:,1:].ravel(),minlength=V)+.5
freq/=freq.sum()
pairs=np.bincount((w[:,:-1]*V+w[:,1:]).ravel(),minlength=V**2).reshape(V,V)
esc=np.maximum(1,2*np.count_nonzero(pairs,axis=1))
base=((pairs+esc[:,None]*freq)/(pairs.sum(1)+esc)[:,None]).astype('float32')
tri,n=np.unique(((w[:,:-2]*V+w[:,1:-1])*V+w[:,2:]).ravel(),return_counts=True)
q=np.load('objectives.npy').astype('int64')
results=[]
for row in q:
 p=base[row[:-1]].copy()
 ctx=(row[:-2]*V+row[1:-1])*V
 for i,(a,b) in enumerate(zip(np.searchsorted(tri,ctx),np.searchsorted(tri,ctx+V)),1):
  if a==b:continue
  escape=2*(b-a)
  denom=n[a:b].sum()+escape
  p[i]*=np.float32(escape/denom)
  p[i,tri[a:b]%V]+=(n[a:b]/denom).astype('float32')
 p=p.astype('float64')
 p/=p.sum(1)[:,None]
 y=row[1:]
 truth=p[np.arange(150),y]
 rank=1+((p>truth[:,None])|((p==truth[:,None])&(np.arange(V)<y[:,None]))).sum(1)
 results.append([-np.log(truth).mean(),np.log(rank).mean(),(rank==1).mean(),(1/rank).mean()])
with read(Path('receipts')/name(27)) as d:
 np.testing.assert_allclose(d['count'],results,atol=1e-11,rtol=0)
print('Count NLL, log rank, accuracy and reciprocal rank match across 1024 objectives.')
