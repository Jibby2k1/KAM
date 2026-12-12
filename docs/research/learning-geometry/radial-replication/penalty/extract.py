import numpy as np
from pathlib import Path
def log(folder,i):
 f,=(folder/'receipts').glob(f'slurm-*_{i}.out')
 a=[s for s in f.read_text().splitlines() if s.startswith(('base ','dot','radial'))]
 assert len(a)==28
 return a
old=Path('../xradial-layout-v1')
data=[];geom=[]
for i in range(18):
 assert log(Path('.'),i)==log(old,i)
 p=Path('receipts')/f'pair{2+i//9}_{20401+i%9}.npz'
 with np.load(p) as z,np.load(old/p) as v:
  for o in '01':
   for a in ['dot','radial']:
    for k in ['loss','temp','stats','norm']:
     np.testing.assert_array_equal(z[a+o+k],v[a+o+k])
   data.append(np.concatenate([z['dot'+o],z['radial'+o]],axis=1))
   geom.append(z['radial'+o+'geometry'])
d=np.array(data).reshape(2,9,2,234,7,4,3)
g=np.array(geom).reshape(2,9,2,2,3,3)
assert np.isfinite(d).all() and np.isfinite(g).all()
np.testing.assert_allclose(d[...,0],d[...,1]+d[...,2],atol=1e-12,rtol=0)
print('All 432 checkpoint hashes and 72 trajectories match. Max offset difference',abs(d[:,:,:,:,1]-d[:,:,:,:,6]).max())
assert abs(d[:,:,:,:,1]-d[:,:,:,:,6]).max()<1e-5
clusters=np.load('cluster.npy')
n=np.bincount(clusters)
x=np.load('code.npy')
w=np.load('category.npy')[x]<2
ids=np.arange(150)
swap=(((w[:,:150]==w[:,ids^1])*(150-np.maximum(ids,ids^1))).sum())
print('Within-class adjacent assignments per visible keys',swap,234*150*151//2)
print('Unequal token ids',((w[:,:150]==w[:,ids^1])*(x[:,:150]!=x[:,ids^1])*(150-np.maximum(ids,ids^1))).sum())
counts=np.bincount((2*w[:,:-1]+w[:,1:]).ravel())
np.savez_compressed('aggregate.npz',fits=d.mean(3),groups=np.stack([a.sum(0) for a in [d.mean((0,1,2))[clusters==i] for i in range(len(n))]]),n=n,geom=g,counts=counts)
