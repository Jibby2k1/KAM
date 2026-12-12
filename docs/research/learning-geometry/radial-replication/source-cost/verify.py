import numpy as np
from pathlib import Path
paths=['stdlib','numpy','xsum','bills','arxiv','c4','news','med']
rows=[]
for j in (0,2):
 for i in range(31501,31510):
  with np.load(f'receipts/pair{j}_{i}.npz') as v:
   rows.append([[v[k+o].sum(-1) for k in ['dot','radial']] for o in ['0','1']])
a=np.array(rows).reshape(2,9,2,2,-1)*1000
u,v=a[0].transpose(2,0,1,3);w,z=a[1].transpose(2,0,1,3)
raw=np.stack([w-u,z-v,w-z-u+v,u-v,w-z])
rng=np.random.default_rng(51826);pos=0
for i,p in enumerate(paths):
 count=[234,48,2048,1522,2048,2048,4096,4096][i]
 d=raw[...,pos:pos+count];pos+=count
 g=np.load('../xradial-'+['penalty','numpy'][i]+'-v1/cluster.npy') if i<2 else np.arange(count)
 groups=len(set(g));means=d.mean((1,2))
 draws=[]
 for _ in range(50):
  weights=np.stack([np.bincount(row,minlength=groups) for row in rng.choice(groups,(400,groups))])[:,g]
  draws.append((weights@means.T)/weights.sum(1,keepdims=True))
 boots=d.mean((2,3))[:,rng.choice(9,(20000,9))].mean(2).T
 out=np.load(p+'-scores.npz')
 np.testing.assert_allclose(out['m'],means.mean(1),atol=1e-9,rtol=0)
 for ax,scores in enumerate([np.vstack(draws),boots]):
  np.testing.assert_allclose(np.percentile(scores,[.03125,99.96875],axis=0),out['limits'][ax],atol=1e-9,rtol=0)
 print(p,'5 means and 20 endpoints verified')
