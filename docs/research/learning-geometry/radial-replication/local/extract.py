from pathlib import Path
import numpy as np
old=Path('../xnamepieces-v1/receipts')
new=Path('receipts')
def trace(p,j,label):
 f,=p.glob(f'slurm-*_{j}.out')
 lines=[x.split()[1:] for x in f.read_text().splitlines() if x.startswith(label+' ')]
 assert [int(x[0]) for x in lines]==[0,128,256,512,768,1024]
 return lines
lengths=[np.load(n+'-span.npy') for n in ('newsheld','medheld','xsum','arxiv')]
groups=[np.array([x==i for i in (0,2,3,4,5)]) for x in lengths]
counts=np.stack([x.reshape(5,64,-1).sum(2) for x in groups])
assert all(np.all(g.sum(0)==1) for g in groups)
sums=np.zeros((2,9,7,4,5,64,2))
for j in range(18):
 h,u=divmod(j,9)
 arm=['dot','radial'][h]
 file=f'pair{2*h}_{31501+u}.npz'
 with np.load(old/file) as o,np.load(new/file) as r:
  base=trace(old,j,arm+'1')
  assert base==trace(new,j,arm+'1')
  for key in ['1loss','1norm']+[f'1_{k}' for k in range(4)]:
   np.testing.assert_array_equal(o[key],r[key])
  for c,mode in enumerate((0,1,3,4,5,6,7)):
   p,data=(old,o) if c==0 else (new,r)
   assert trace(p,j,arm+str(mode))[0]==base[0]
   for k,g in enumerate(groups):
    v=data[f'{mode}_{k}']
    assert v.shape==g.shape[1:]+(2,) and np.isfinite(v).all() and (v[...,0]>=0).all() and np.isin(v[...,1],[0,1]).all()
    out=sums[h,u,c,k]
    for i,m in enumerate(g):
     out[i]=(v*m[...,None]).reshape(64,-1,2).sum(1,dtype=float)
     np.testing.assert_allclose(out[i].sum(0),v[m].sum(0,dtype=float),rtol=1e-10)
    np.testing.assert_allclose(out.sum((0,1)),v.sum((0,1),dtype=float),rtol=1e-10)
 print(arm,31501+u,'exact pooled replay and subgroup checks passed',flush=True)
prior=np.load('../xnamepieces-v1/aggregate.npz')
np.testing.assert_allclose(sums[:,:,:2].sum(-3),prior['sums'][:,:,:2,:,0],rtol=1e-10)
np.savez_compressed('aggregate.npz',sums=sums,counts=counts)
