from pathlib import Path
import json,numpy as np
expected=json.load(open('expected.json'))
events=[]
for name in ('xsum','arxiv'):
 c=np.load(name+'-span.npy')[:512]>0
 d=np.zeros_like(c);d[:,1:]=c[:,:-1]
 events.append(2*c+d)
counts=np.array([[[(b==i).sum() for i in range(4)] for b in e.reshape(64,-1)] for e in events])
assert (counts.sum(-1)==1200).all()
data=np.empty((2,9,7,2,2,2,2,2,64,4))
geom=np.empty((2,9,7,3,2))
for h in range(2):
 for i in range(9):
  key=f'pair{2*h}_{31501+i}'
  with np.load(Path('receipts')/(key+'.npz')) as r:
   for j in [2,3]:assert r[f'hash{j}'].tolist()==expected[key][j]
   for j in range(7):
    geom[h,i,j]=r[f'geo{j}']
    for k in range(2):
     data[h,i,j,k]=r[f'e{j}_{k}']
assert np.isfinite(data).all() and np.min(data)>=0 and np.isfinite(geom).all()
assert np.max(geom[:,:,0])==0
assert (data[:,:,0]==data[:,:,0,:,:,0:1]).all()
assert (data[:,:,0]==data[:,:,0,:,0:1]).all()
print('All 36 training traces and old predictions verified. Initial geometries match. Initial crosses exact.')
np.savez_compressed('aggregate.npz',sums=data,counts=counts,geometry=geom)
