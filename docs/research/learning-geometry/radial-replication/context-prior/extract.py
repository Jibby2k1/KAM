from pathlib import Path
import numpy as np
old=Path('../xradial-sourcecost-v1')
def hashes(root,j):
 f,=(root/'receipts').glob(f'slurm-*_{j}.out')
 return [s for s in f.read_text().splitlines() if s.startswith(('dot','radial'))]
v=[];params=[];err=[]
for j in range(18):
 h=hashes(Path('.'),j)
 assert len(h)==24 and h==hashes(old,j)
 f=Path('receipts')/f'pair{2*(j//9)}_{31501+j%9}.npz'
 with np.load(f) as a,np.load(old/f) as b:
  for o in '01':
   for arm in ['dot'+o,'radial'+o]:
    for ext in ['loss','norm','stats']:np.testing.assert_array_equal(a[arm+ext],b[arm+ext])
    np.testing.assert_allclose(a[arm+'dev'],b[arm][:234].sum(-1),atol=1e-8,rtol=0)
    v.append(a[arm]);params.append(a[arm+'alpha'])
x=np.array(v).reshape(2,9,2,2,-1,8)
alpha=np.array(params).reshape(2,9,2,2)
assert np.isfinite(x).all() and ((alpha>=0)&(alpha<=2)).all()
print('All 432 hashes, 72 training traces and 16848 development scores verified')
from collections import Counter,defaultdict
dev=np.load('dev.npy')
un=Counter(dev[:,1:].ravel())
pairs=defaultdict(Counter)
for a,b in zip(dev[:,:-1].ravel(),dev[:,1:].ravel()):pairs[int(a)][int(b)]+=1
def direct(row):
 u=[];v=[]
 for a,b in zip(row,row[1:]):
  q=(un[b]+.5)/(dev.shape[0]*150+1023)
  c=pairs[a]
  u.append(q);v.append((c[b]+len(c)*q)/(sum(c.values())+len(c)) if c else q)
 return [-np.log(z).mean() for z in [u,v]]
pos=0
for j,p in enumerate(['sklearn','matplotlib','torch','scipy','sympy','pandas']):
 c=np.load(( '' if j<3 else '../xradial-tilt-v1/')+p+'-cluster.npy')
 rows=np.load(p+'.npy')
 n=len(c)
 a=x[...,pos:pos+n,:];pos+=n
 dif=np.abs(np.roll(a[...,0],n//2,axis=-1)-a[...,7])
 size=np.minimum(32,n-(np.arange(n)//32)*32)
 same=size==np.roll(size,n//2)
 print(p,'max equal shape',dif[...,same].max(initial=0),'changed shape',dif[...,~same].max(initial=0))
 assert dif[...,same].max(initial=0)<1e-10 and dif.max()<1e-6
 control=np.array([direct(r) for r in rows])
 for i,col in enumerate([1,5]):assert abs(a[...,col]-control[:,i]).max()<1e-10
 if j>=3:
  prior=np.load('../xradial-tilt-v1/'+p+'-agg.npz')['fits'][...,0]
  np.testing.assert_allclose(prior,a[...,0].mean(-1),atol=1e-7,rtol=0)
 g=a.mean((0,1,2))
 np.savez_compressed(p+'-agg.npz',fits=a.mean(4),groups=np.stack([g[:,c==i].sum(1) for i in np.unique(c)]),n=np.bincount(c),beta=alpha,bytes=np.load('length.npy')[rows[:,1:]].sum())
 print(p,n,'Donor and both count tables verified')
assert pos==x.shape[-2]
