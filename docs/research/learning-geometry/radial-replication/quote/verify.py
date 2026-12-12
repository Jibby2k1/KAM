import numpy as np
from pathlib import Path
rows=[]
for i in range(27):
 with np.load(Path('receipts')/f'pair{i//9}_{31501+i%9}.npz') as v:
  rows.append([[v[k+o][:282,0] for k in ['dot','radial']] for o in '01'])
a=np.array(rows).reshape(3,9,2,2,282)*1000
rng=np.random.default_rng(51828)
for j,sl in enumerate([slice(234),slice(234,None)]):
 cluster=np.load('../xradial-'+['penalty','numpy'][j]+'-v1/cluster.npy')
 g=len(np.unique(cluster))
 w=np.stack([np.bincount(r,minlength=g) for r in rng.choice(g,(20000,g))])[:,cluster]
 idx=rng.choice(9,(20000,9))
 for arm in range(2):
  for base in [0,2]:
   x=a[base,:,:,arm,sl]-a[1,:,:,arm,sl]
   bygroup=w@x.mean((0,1))/w.sum(1)
   byseed=x.mean((1,2))[idx].mean(1)
   print(j,arm,base,x.mean(),np.percentile(bygroup,.3125),np.percentile(byseed,.3125))
