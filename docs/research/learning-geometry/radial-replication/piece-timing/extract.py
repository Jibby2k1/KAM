from pathlib import Path
import numpy as np
old=Path('../xpiececause-v1/receipts')
new=Path('receipts')
def trace(p,j,label):
 f,=p.glob(f'slurm-*_{j}.out')
 lines=[x.split()[1:] for x in f.read_text().splitlines() if x.startswith(label+' ')]
 assert [int(x[0]) for x in lines]==[0,128,256,512,768,1024]
 return lines
masks=[np.load(n+'-controls.npy') for n in ('newsheld','medheld','xsum','arxiv')]
groups=[np.array([(2*x[0]+x[3])==i for i in range(4)]) for x in masks]
counts=np.stack([x.reshape(4,64,-1).sum(2) for x in groups])
assert all(np.all(g.sum(0)==1) for g in groups)
sums=np.zeros((2,9,5,4,4,64,2))
for j in range(18):
 h,u=divmod(j,9)
 arm=['dot','radial'][h]
 file=f'pair{2*h}_{31501+u}.npz'
 with np.load(old/file) as o,np.load(new/file) as r:
  base=trace(old,j,arm+'5')
  assert base==trace(new,j,arm+'0')
  for key in ['loss','norm']+[f'_{k}' for k in range(4)]:
   np.testing.assert_array_equal(o['5'+key],r['0'+key])
  for c,mode in enumerate(range(5)):
   p,data=(new,r)
   assert trace(p,j,arm+str(mode))[0]==base[0]
   for k,g in enumerate(groups):
    v=data[f'{mode}_{k}']
    assert v.shape==g.shape[1:]+(2,) and np.isfinite(v).all() and (v[...,0]>=0).all() and np.isin(v[...,1],[0,1]).all()
    out=sums[h,u,c,k]
    for i,m in enumerate(g):
     out[i]=(v*m[...,None]).reshape(64,-1,2).sum(1,dtype=float)
     np.testing.assert_allclose(out[i].sum(0),v[m].sum(0,dtype=float),rtol=1e-10)
    np.testing.assert_allclose(out.sum((0,1)),v.sum((0,1),dtype=float),rtol=1e-10)
 print(arm,31501+u,'exact Gated 2 replay and subgroup checks passed',flush=True)
prior=np.load('../xpiececause-v1/aggregate.npz')
np.testing.assert_allclose(sums[:,:,0].sum(-3),prior['sums'][:,:,4].sum(-3),rtol=1e-10)
np.savez_compressed('aggregate.npz',sums=sums,counts=counts)
