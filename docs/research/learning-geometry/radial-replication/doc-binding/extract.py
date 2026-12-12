from pathlib import Path
import numpy as np
old=Path('../xradial-sourcecost-v1')
def hashes(root,j):
 f,=(root/'receipts').glob(f'slurm-*_{j}.out')
 return [s for s in f.read_text().splitlines() if s.startswith(('dot','radial'))]
v=[]
for j in range(18):
 h=hashes(Path('.'),j)
 assert len(h)==24 and h==hashes(old,j)
 f=Path('receipts')/f'pair{2*(j//9)}_{31501+j%9}.npz'
 with np.load(f) as a,np.load(old/f) as b:
  for o in '01':
   for arm in ['dot'+o,'radial'+o]:
    for ext in ['loss','norm','stats']:np.testing.assert_array_equal(a[arm+ext],b[arm+ext])
    v.append(a[arm][...,1]-a[arm][...,0])
# sample, seed, order, head, checkpoint, function, block, order, assignment, sham, query
z=np.array(v).reshape(2,9,2,2,6,44,2,2,2,2,2)
assert np.isfinite(z).all()
lab=np.load('labels.npz')
s=(2*lab['first']-1)[:,None,None,None,None,None]*np.array([1,-1])[:,None,None]*np.array([1,-1])
margin=s*z
main=margin.mean((-3,-2,-1))
sham=.5*abs(z[...,1,:]-z[...,0,:]).mean((-1,-2))
complete=(margin>0).all((-3,-1)).mean(-1)
respond=(margin.mean(-3)>0).all(-1).mean(-1)
accuracy=((margin>0)+.5*(margin==0)).mean((-3,-2,-1))
loss=np.logaddexp(0,-margin).mean((-3,-2,-1))
m=np.stack([main,sham,main-sham,complete,respond,accuracy,loss],-1)
f=m.mean((5,6,7))
g=lab['g']
a=m.mean((0,1,2,6,7))
groups=np.stack([a[:,:,g==j].sum(2) for j in np.unique(g)])
np.savez_compressed('aggregate.npz',fits=f,groups=groups,n=np.bincount(g),positions=m.mean((0,1,2,5)))
print('432 hashes and all 72 training traces match. Margins',z.shape,'ties',np.sum(z==0))
