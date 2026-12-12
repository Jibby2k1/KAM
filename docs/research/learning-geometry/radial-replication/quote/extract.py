from pathlib import Path
import numpy as np
old=Path('../xradial-sourcecost-v1')
def logs(root,i):
 f,=(root/'receipts').glob(f'slurm-*_{i}.out')
 return [l for l in f.read_text().splitlines() if l.startswith(('dot','radial'))]
bag=[];ts=[]
for i in range(27):
 k=i//9;seed=31501+i%9
 p=Path('receipts')/f'pair{k}_{seed}.npz'
 if not k:
  h=logs(Path('.'),i)
  assert len(h)==24 and logs(old,i+9)==h
 with np.load(p) as a,np.load(old/'receipts'/f'pair2_{seed}.npz') as b:
  for o in '01':
   for arm in ('dot'+o,'radial'+o):
    if not k:
     for s in ['norm','loss','stats','tokens']:np.testing.assert_array_equal(a[arm+s],b[arm+s])
     np.testing.assert_allclose(a[arm][:,0],b[arm].sum(-1),atol=1e-12)
    else:np.testing.assert_array_equal(a[arm][:,:2],a[arm][:,2:])
    bag.append(a[arm]);ts.append(a[arm+'tokens'])
v=np.array(bag).reshape(3,9,2,2,-1,4)
t=np.array(ts).reshape(3,9,2,2,8,2046)
assert np.isfinite(v).all()
print('216 hashes, 36 trajectories, raw document scores and null bias controls passed')
pos=0
for j,(p,n) in enumerate(zip(['stdlib','numpy','xsum','bills','arxiv','c4','news','med'],[234,48,2048,1522,2048,2048,4096,4096])):
 x=v[...,pos:pos+n,:];pos+=n
 np.testing.assert_allclose(x[...,0].sum(-1)*150,t[...,j,:].sum(-1),rtol=1e-10)
 np.testing.assert_allclose(x[...,1].sum(-1)*150,t[...,j,34],atol=1e-8)
 y=np.concatenate([x[...,:2],x[:1,...,2:]])
 cluster=np.load('../xradial-'+['penalty','numpy'][j]+'-v1/cluster.npy') if j<2 else np.arange(n)
 groups=np.stack([np.bincount(cluster,weights=u) for u in y[...,0].mean((1,2)).reshape(8,n)]).reshape(4,2,-1)
 orig=np.load(old/(p+'.npz'))['fits'].sum(-1)
 np.testing.assert_allclose(y[0,...,0].mean(-1),orig[1],atol=1e-11)
 np.savez_compressed(p+'.npz',fits=y.mean(-2),groups=groups,n=np.bincount(cluster),gap=(orig[1]-orig[0]).mean((0,1)))
assert pos==v.shape[-2]
