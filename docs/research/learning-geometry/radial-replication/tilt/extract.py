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
    v.append(a[arm]);params.append(a[arm+'alpha']);err.append(a[arm+'checks'])
x=np.array(v).reshape(2,9,2,2,982,10)
alpha=np.array(params).reshape(2,9,2,2)
assert np.isfinite(x).all() and ((alpha>=0)&(alpha<=2)).all()
print('All 432 hashes, 72 training traces and 16848 development scores verified')
print('Checks max and KL minimum',np.max(np.array(err)[...,:3],(0,1)),np.min(np.array(err)[...,3]))
reg=x[...,3]-x[...,[0,2]].min(-1)
assert reg.min()>-1e-10 and reg.max()<np.log(2)/150+1e-10
np.testing.assert_allclose(x[...,0]-x[...,2],x[...,5]-x[...,6],atol=1e-10)
np.testing.assert_allclose(x[...,5],x[...,7]-x[...,8],atol=1e-10)
print('Regret range',reg.min(),reg.max())
def dist(a):
 k=np.bincount(a[:,1:].ravel(),minlength=2046)+.5
 return k/k.sum()
root=Path('../xradial-scale-v1')
dev=dist(np.load('dev.npy'))
med=np.load(root/'medfit.npy')[:16384]
train=np.stack([dist(np.vstack([np.load(root/('news'+s+'.npy'))[:16384],med])) for s in ['fit','held']])
mask=np.argsort(-abs(dev-train),axis=1,kind='stable')[:,:32]
pos=0
for p in ['scipy','sympy','pandas']:
 y=np.load(p+'.npy')[:,1:];n=len(y)
 c=np.load(p+'-cluster.npy')
 a=x[...,pos:pos+n,:];pos+=n
 for j in range(2):
  outside=~np.isin(y,mask[j])
  np.testing.assert_allclose(a[j,...,9].mean((0,1,2)),outside.mean(1),atol=1e-10)
  delta=np.where(~outside,np.log(dev[y]/train[j,y]),0)
  np.testing.assert_allclose(a[j,...,7],alpha[j,...,None]*delta.mean(1),atol=1e-10)
 f=a.mean(4)
 g=a.mean((0,1,2))
 uni=-np.log(np.vstack([train,dev])[:,y]).mean((1,2))
 groups=np.stack([g[:,c==i].sum(1) for i in np.unique(c)])
 lengths=np.load('length.npy')[y].sum()
 np.savez_compressed(p+'-agg.npz',fits=f,n=np.bincount(c),groups=groups,alpha=alpha,bytes=lengths,uni=uni)
 print(p,len(c),len(np.unique(c)),lengths)
