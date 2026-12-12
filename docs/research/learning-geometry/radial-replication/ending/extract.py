import numpy as np
from pathlib import Path
new=Path('receipts')
old=Path('grouped/receipts')
def hashes(folder,i):
 f,=folder.glob(f'slurm-*_{i}.out')
 return [s for s in f.read_text().splitlines() if s.startswith(('0 ','1 '))]
p=np.load('tokens.npz')
chars=p['held'].reshape(128,4,16,38)[:,:,0,-5:]
def shared(k):
 c=chars[:,:,k]
 return (c[:,:,None]==c[:,None,:]).sum(2)>1
collision=np.stack([shared(k) for k in [4,2,3,4]])
allx=[]
for i in range(18):
 h=hashes(new,i)
 assert h==hashes(old,i) and len(h)==12
 f=f'pair{2*(i//9)}_{1720+i%9}.npz'
 with np.load(new/f) as v,np.load(old/f) as u:
  for key in ['idx','loss0','loss1']:np.testing.assert_array_equal(v[key],u[key])
  for arm in '01':
   np.testing.assert_array_equal(v[arm][:,:8192],u[arm][:,:8192])
   assert np.isfinite(v[arm]).all()
   m=v[arm].reshape(6,4,128,4,16)*p['label'].reshape(128,4,16)
   allx.append((m>0).all(-1))
z=np.array(allx).reshape(2,9,2,6,4,128,4)
np.savez_compressed('aggregate.npz',success=z,collision=collision)
print('216 hashes, 36 traces, all batches and all original logits reproduced exactly')
