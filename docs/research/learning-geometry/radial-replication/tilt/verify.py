import numpy as np
from pathlib import Path
v=[]
for k in [0,2]:
 for j in range(31501,31510):
  with np.load(Path('receipts')/f'pair{k}_{j}.npz') as a:
   for o in '01':
    v.append([a[m+o] for m in ['dot','radial']])
v=np.array(v).reshape(2,9,2,2,-1,10)
rng=np.random.default_rng(51829)
pos=0
for p in ['scipy','sympy','pandas']:
 c=np.load(p+'-cluster.npy')
 k=len(np.unique(c))
 w=np.array([np.bincount(row,minlength=k) for row in rng.choice(k,(20000,k))])[:,c]
 i=rng.choice(9,(20000,9))
 u=v[:,:,:,:,pos:pos+len(c)]
 pos+=len(c)
 for arm in [0,1]:
  x=u[:,:,:,arm]
  gain=x[...,5]-x[...,6]
  for baseline in [0,1]:
   y=1000*(gain+x[...,baseline]-x[...,0])
   docs=w@y.mean((0,1,2))/w.sum(1)
   seeds=y.mean((0,2,3))[i].mean(1)
   print(p,arm,baseline,y.mean(),np.percentile(docs,5/24),np.percentile(seeds,5/24))
