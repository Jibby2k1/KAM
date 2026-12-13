"""Independent paired estimates and bootstrap using a different contraction."""
import csv
from replay import load
import numpy as np
x=load()
n=x.shape[-2]
rows=list(csv.DictReader(open('tests.csv')))
assert len(rows)==20
delta=[]
for r in rows:
 label=r['contrast']
 parts=label.split('-')
 j=int(parts[1]=='radial')
 m=1 if r['metric']=='cal' else 3
 def effect(w,control):
  a=x[:,:,w,j,:,:,m]
  return a[:,:,control]-a[:,:,2]
 if parts[0]=='width':d=effect(1,4)-effect(0,4)
 else:d=effect(int(parts[0]=='384'),4 if parts[2]=='clamp' else 0)
 np.testing.assert_allclose(d.mean(),float(r['estimate']),atol=1e-12,rtol=0)
 delta.append(d)
rng=np.random.default_rng(50101)
s=rng.integers(6,size=(50000,6))
o=rng.integers(4,size=(50000,4))
v=np.stack(delta).transpose(3,0,1,2).reshape(n,-1)
b=[]
for i in range(0,len(s),250):
 docs=rng.integers(n,size=(250,n))
 counts=np.stack([np.bincount(a,minlength=n) for a in docs])
 data=(counts.astype(float)@v).reshape(250,20,6,4).transpose(0,2,3,1)
 b.append(data[np.arange(250)[:,None,None],s[i:i+250,:,None],o[i:i+250,None,:]].mean((1,2))/n)
bounds=np.quantile(np.concatenate(b),[.00125,.99875],axis=0)
np.testing.assert_allclose(bounds,[[float(r[k]) for r in rows] for k in ('lo','hi')],atol=1e-11,rtol=0)
print('Independent enumeration of the sampled start and order grids reproduced all 20 estimates and 40 confidence endpoints.')
