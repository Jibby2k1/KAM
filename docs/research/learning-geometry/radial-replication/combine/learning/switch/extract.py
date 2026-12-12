import numpy as np
from pathlib import Path
def hashes(root,j,cell):
 f,=root.glob(f'slurm-*_{j//2}.out')
 block=f.read_text().split(f'start {1900+j} {cell}\n')[1].split('start ')[0]
 return [s for s in block.splitlines() if s.startswith('3 ')]
new,old=Path('receipts'),Path('../../confirmation/receipts')
data=np.load('tokens.npz')
y=data['y'].reshape(256,16,4)
r=[]
for cell in (0,2):
 for j in range(32):
  h=hashes(old,j,cell)
  assert len(h)==6 and hashes(new,j,cell)==h
  f=f'pair{cell}_{1900+j}.npz'
  with np.load(new/f) as a,np.load(old/f) as b:
   for k in ['idx','loss3','3']:np.testing.assert_array_equal(a[k],b[k])
   assert np.isfinite(a['edits']).all()
   z=np.vstack([a['3'][-1,16384:32768],a['edits']]).reshape(7,256,16,4)
   m=z*y
   r.append(np.stack([(m>0).all(2).mean(2),np.logaddexp(0,-m).mean((2,3)),(m>0).mean((2,3)),(np.sign(z)!=np.sign(z[:1])).mean((2,3))],-1).reshape(7,64,4,4).mean(2))
r=np.array(r).reshape(2,32,7,64,4)
np.testing.assert_allclose(r[:,:,0,:,:2],np.load('../../confirmation/aggregate.npz')['held'][:,:,1,1,-1,:,[2,1]].transpose(1,2,3,0))
np.savez_compressed('aggregate.npz',z=r)
print('384 hashes, all 64 traces and original logits exact. Confirmation metrics reproduced.')
