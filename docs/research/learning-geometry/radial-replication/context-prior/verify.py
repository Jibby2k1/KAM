import numpy as np
from pathlib import Path
rows=[]
for k in (0,2):
 for j in range(31501,31510):
  with np.load(Path('receipts')/f'pair{k}_{j}.npz') as v:
   for o in '01':rows.append([v[m+o] for m in ['dot','radial']])
v=np.array(rows).reshape(2,9,2,2,-1,8)
rng=np.random.default_rng(51830)
pos=0
for p in ['sklearn','matplotlib','torch']:
 c=np.load(p+'-cluster.npy')
 k=len(np.unique(c))
 w=np.array([np.bincount(row,minlength=k) for row in rng.choice(k,(20000,k))])[:,c]
 i=rng.choice(9,(20000,9))
 u=v[:,:,:,:,pos:pos+len(c)]
 pos+=len(c)
 for arm in [0,1]:
  x=u[:,:,:,arm]
  for a,b in [(1,3),(4,3),(5,6)]:
   y=1000*(x[...,a]-x[...,b])
   docs=w@y.mean((0,1,2))/w.sum(1)
   seeds=y.mean((0,2,3))[i].mean(1)
   print(p,arm,a,y.mean(),np.percentile(docs,5/36),np.percentile(seeds,5/36))
