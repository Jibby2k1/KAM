import numpy as np
from pathlib import Path
p=np.load('tokens.npz')
h=p['held'].reshape(128,4,16,38)[:,:,0,-5:]
a=np.load('aggregate.npz')['held']
print('final perfect by seed')
print(a[:,:,:,-1,:,2].mean(-1).round(3))
print('update 256 by seed')
print(a[:,:,:,3,:,2].mean(-1).round(3))
items=[]
for j in range(18):
 with np.load(Path('receipts')/f'pair{2*(j//9)}_{1720+j%9}.npz') as f:
  for arm in '01':
   items.append((f[arm][-1,:8192]*p['label']>0).reshape(128,4,16).all(-1))
z=np.stack(items).reshape(2,9,2,128,4)
np.testing.assert_allclose(z.mean((-1,-2)),a[:,:,:,-1,:,2].mean(-1))
for k in (2,3,4):
 n=(h[:,None,:,k]==h[:,:,None,k]).sum(-1)
 print(k,'shared', (n>1).sum())
 for mask in (n==1,n>1):
  print(z[...,mask].mean((1,3)).round(4))
print('errors on queries with shared final character as fraction of all errors')
mask=(h[:,None,:,-1]==h[:,:,None,-1]).sum(-1)>1
print((~z[...,mask]).sum((1,3))/(~z).sum((1,3,4)))
