from pathlib import Path
import numpy as np
root=Path('../xradial-crossed-v1')
def lines(d,i):
 f,=(d/'receipts').glob(f'slurm-*_{i}.out')
 return [s for s in f.read_text().splitlines() if s.startswith('radial')]
bag=[];tokens=[]
for j in range(18):
 h=lines(Path('.'),j)
 assert len(h)==12 and h==lines(root,j)[-24:-12]
 f=Path('receipts')/f'pair{2*(j//9)}_{31501+j%9}.npz'
 with np.load(f) as a,np.load(root/f) as b:
  for o in '01':
   k='radial'+o
   for ext in ['norm','loss','stats']:np.testing.assert_array_equal(a[k+ext],b[k+ext])
   np.testing.assert_allclose(a[k][:282],b[k][-1,:,0,:,0],atol=1e-7,rtol=0)
   for arm in ['dot'+o,k]:
    bag.append(a[arm]);tokens.append(a[arm+'tokens'])
v=np.array(bag).reshape(2,9,2,2,-1,4)
t=np.array(tokens).reshape(2,9,2,2,8,2046)
assert np.isfinite(t).all() and np.isfinite(v).all()
print('216 radial hashes, 36 training trajectories and panel scores passed')
s=Path('../xradial-scale-v1')
def read(k):return np.load(s/(k+'.npy'))
def counts(a):return np.bincount(a[:,1:].ravel(),minlength=2046)
c=np.array([counts(read('news'+p)[:16384])+counts(read('medfit')) for p in ['fit','held']])
logp=np.log((c+.5)/(c.sum(1,keepdims=True)+1023))
ratio=logp[0]-logp[1]
classes=np.digitize(ratio,[-np.log(2),0,np.log(2)])
panels=[np.load('code.npy'),np.load('numpy.npy')]+[np.load('../xradial-online-v1/'+p+'.npy') for p in ['xsum','bills','arxiv','c4']]+[read(p+'held')[16384:] for p in ['news','med']]
pos=0
for idx,(x,p) in enumerate(zip(panels,['stdlib','numpy','xsum','bills','arxiv','c4','news','med'])):
 n=len(x)
 cluster=np.load('../xradial-'+['penalty','numpy'][idx]+'-v1/cluster.npy') if idx<2 else np.arange(n)
 y=v[...,pos:pos+n,:];pos+=n
 np.testing.assert_allclose(y.sum((-1,-2))*150,t[...,idx,:].sum(-1),rtol=1e-10)
 doc=y.sum(-1).mean((1,2))
 groups=np.stack([np.bincount(cluster,weights=u) for u in doc.reshape(4,n)]).reshape(2,2,-1)
 f=t[...,idx,:].mean((1,2))/(150*n)
 contributions=np.stack([f[...,classes==i].sum(-1) for i in range(4)],-1)
 np.savez_compressed(p+'.npz',fits=y.mean(-2),groups=groups,n=np.bincount(cluster),freq=contributions,unigram=-logp@counts(x)/(150*n))
 print(p,n,len(np.unique(cluster)))
assert pos==v.shape[-2]
