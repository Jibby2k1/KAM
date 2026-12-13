"""Independent paired estimates and bootstrap using a different contraction."""
import csv
from replay import load
import numpy as np
x,y=load()
n=x.shape[-2]
rows=list(csv.DictReader(open('tests.csv')))
assert len(rows)==20
delta=[]
for r in rows:
 label=r['contrast']
 arch,mode,kind=label.split('-')
 i=int(arch=='radial')
 if mode=='both':
  a,b,c,e,h=np.moveaxis(y[:,:,i],2,0)
  d=e-a if kind=='intact' else (e+a)-(b+c)
 else:
  p=x[:,:,i,:,:,int(mode=='C'),:,0]
  ss,sc,cs,cc=(p[:,:,u,v] for u,v in np.ndindex(2,2))
  d=dict(forward=(cc+cs-ss-sc)/2,backward=(sc+cc-ss-cs)/2,interaction=(cc+ss)-(cs+sc),advantage=cc-ss)[kind]
 np.testing.assert_allclose(d.mean(),float(r['estimate']),atol=1e-12,rtol=0)
 delta.append(d)
rng=np.random.default_rng(49931)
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
