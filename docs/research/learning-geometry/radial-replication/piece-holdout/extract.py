import numpy as np,json
from pathlib import Path
expected=json.load(open('expected.json'))
keys=[f'pair{2*h}_{31501+i}' for h in range(2) for i in range(9)]
files=[Path('receipts')/(key+'.npz') for key in keys]
for key,f in zip(keys,files):
 with np.load(f) as r:
  for i in range(4):
   assert r[f'hash{i}'].tolist()==expected[key][i]
  for k in range(2):
   for i in (2,3):
    e=r[f'error{i}_{k}']
    assert e.shape==(32,4) and e.min()>=0 and e.max()<=.0001
print('72 exact training, norm and prediction replays with 432 checkpoint hashes verified.',flush=True)
events=[]
for source in ('xsum','arxiv'):
 c=np.load(source+'-span.npy')>0
 d=np.zeros_like(c);d[:,1:]=c[:,:-1]
 events.append(2*c+d)
n=np.array([[(e==g).reshape(64,-1).sum(1) for g in range(4)] for e in events])
assert (n.sum(1)==4800).all()
sums=np.empty((2,9,2,10,4,64,2))
errors=[]
for j,f in enumerate(files):
 with np.load(f) as r:
  for k,event in enumerate(events):
   rows=[r[f'base{i}_{k}'] for i in (0,1)]
   for i in (2,3):
    z=r[f'cells{i}_{k}']
    assert z.shape==(2,2,2048,150,2)
    errors.append(r[f'error{i}_{k}'].max(0))
    same=(event==0)|(event==3)
    assert abs(z[:,0,:,:,0]-z[:,1,:,:,0])[:,same].max()<=.0001
    rows.extend(z.reshape(4,2048,150,2))
   for i,v in enumerate(rows):
    assert v.shape==(2048,150,2) and np.isfinite(v).all() and v.min()>=0 and np.isin(v[...,1],[0,1]).all()
    out=sums[j//9,j%9,k,i]
    for g in range(4):
     m=event==g
     out[g]=(v*m[...,None]).reshape(64,-1,2).sum(1,dtype=float)
     np.testing.assert_allclose(out[g].sum(0),v[m].sum(0,dtype=float),rtol=1e-10)
    np.testing.assert_allclose(out.sum((0,1)),v.sum((0,1),dtype=float),rtol=1e-10)
print('Direct metrics and mask-matched nulls passed. Maximum errors by sham and null',np.max(errors,0))
np.savez_compressed('aggregate.npz',sums=sums,counts=n)
