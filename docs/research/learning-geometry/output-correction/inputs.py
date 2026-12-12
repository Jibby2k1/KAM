import numpy as np,json
from pathlib import Path
v=json.load(open('../xbyte-neural-v1/stream.json'))['model']['vocab']
words=[bytes(ord(c)-256 for c in w) for w,i in sorted(v.items(),key=lambda kv:kv[1]) if i>=2]
first=np.array([w[0] for w in words])
V=len(words)
a,b=[np.load(p+'fit.npz')['x'].astype(np.int64) for p in ['../xbyte-neural-v1/S','../xbyte-shift-v1/M']]
ix=np.random.default_rng(71429).permutation(16384)[:8192]
a[ix]=b[ix]
k=np.random.default_rng(91287).integers(64,129,len(a))
hi=np.array([len(w) for w in words])[a[:,:128]].cumsum(1)
end=(hi<=k[:,None]).sum(1)
assert end.min()>0 and end.max()<128
hist=np.bincount([words[row[j]][c-cum[j-1]] for row,j,c,cum in zip(a,end,k,hi)],minlength=256)/len(a)
anchor=a[np.arange(len(a)),end-1]
perm=np.random.default_rng(8711).permutation(len(a))
x=a[perm]
active=x[:,1:]>=0
length=active.reshape(512,-1).sum(1)
assert length.sum()==2462995
scale=length.mean()/length
w=np.broadcast_to(np.repeat(scale,32)[:,None],active.shape)
ids=x[:,1:][active];prev=x[:,:-1][active]
u=np.bincount(ids,minlength=V)+.5
q=np.bincount(prev*V+ids,weights=w[active],minlength=V*V).reshape(V,V)+10*u/u.sum()
total=q.sum(1)
q/=total[:,None]
mass=np.stack([np.bincount(first,weights=row,minlength=256) for row in q])
add=.025*length.mean()/32*np.bincount(anchor,minlength=V)
alpha=add/(total+add)
fixed=.025/1.025
names=['fineweb','c4','arxiv','pubmed']
meta=dict(hist=hist,alpha=alpha,frequent=(u>=128)&np.array([s.isalpha() for s in words]),fmt=np.array([s[-1:]==b' ' or s[-1:] in [b',',b'.'] for s in words]))
for k,pref in enumerate(['../xbyte-neural-v1/S','../xbyte-shift-v1/M']):
 rows=[np.load(pref+n+'.npz')['x'][768:].astype(np.int64) for n in names]
 pairs=[np.where(row[:,1:]>=0,row[:,:-1]*V+row[:,1:],-1) for row in rows]
 def frequencies(z):
  p=np.bincount(z[z>=0],minlength=V**2);return p/p.sum()
 common=np.minimum.reduce([frequencies(z) for z in pairs])
 print('matched',k,common.sum(),np.count_nonzero(common))
 for n,z in zip(names,pairs):
  prob=frequencies(z)
  weights=np.divide(common,prob,out=np.zeros_like(common),where=prob>0)
  r=np.where(z>=0,weights[z],0)
  assert abs(r.sum()/(z>=0).sum()-common.sum())<1e-10
  meta[n+str(k)]=r.astype(np.float32)
np.savez_compressed('inputs.npz',**meta)
print('alpha',alpha.min(),alpha.max(),np.sum(hist))
