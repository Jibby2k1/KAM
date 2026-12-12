import numpy as np
from pieces import sources,repeat
from pathlib import Path
a=np.load('aggregate.npz')
z=a['sums'].sum(-2)/a['counts'].sum(-1)[...,None]
for k,(n,x) in enumerate((n,x) for n,x in sources() if not n.endswith('fit')):
 m=np.load(n+'-span.npy')
 masks=[m>=0,m>0,m==0,repeat(x,m)>0]
 for i in range(2):
  for j in range(9):
   with np.load(Path('receipts')/f'pair{2*i}_{31501+j}.npz') as data:
    for c in range(3):
     v=data[f'{c}_{k}']
     assert np.isin(v[...,1],[0,1]).all()
     for t,mask in enumerate(masks):
      direct=v[mask].mean(0,dtype=float)
      np.testing.assert_allclose(direct,z[i,j,c,k,t],atol=1e-9,rtol=1e-10)
 print(n,'direct metrics matched, binary top-one indicators verified',flush=True)
