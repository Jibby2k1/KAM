import numpy as np
from pathlib import Path
p=np.load('tokens.npz')
y=p['y'].reshape(256,16,4)
new=Path('receipts')
old=Path('../confirmation/receipts')
def hashes(folder,j,cell,k):
 f,=folder.glob(f'slurm-*_{j//2}.out')
 b=f.read_text().split(f'start {1900+j} {cell}\n')[1].split('start ')[0]
 return [l for l in b.splitlines() if l.startswith(k+' ')]
def stats(z):
 m=z.reshape(10,256,16,4)*y
 return np.stack([(m>0).mean((2,3)),np.logaddexp(0,-m).mean((2,3)),(m>0).all(2).mean(-1),(m[:,:,y[0].sum(1)==0]>0).mean((2,3))],-1).reshape(10,64,4,4).mean(2)
out=[]
for cell in (0,2):
 for j in range(32):
  fn=f'pair{cell}_{1900+j}.npz'
  with np.load(new/fn) as f,np.load(old/fn) as g:
   np.testing.assert_array_equal(f['idx'][:,:1024],g['idx'])
   rng=np.random.default_rng(1900+j+9900)
   expected=(4*np.stack([rng.permutation(4096) for _ in range(8)])[:,:,None]+np.arange(4)).reshape(2048,64)
   for idx in f['idx']:np.testing.assert_array_equal(idx,expected)
   for k in ['1','3']:
    h=hashes(new,j,cell,k)
    assert len(h)==10 and hashes(old,j,cell,k)==h[:6]
    np.testing.assert_array_equal(f[k][:6],g[k])
    np.testing.assert_array_equal(f['loss'+k][:1024],g['loss'+k])
    assert np.isfinite(f[k]).all() and np.isfinite(f['loss'+k]).all()
    out.append(np.stack([stats(x) for x in np.split(f[k],3,axis=1)]))
z=np.array(out).reshape(2,32,2,3,10,64,4)
np.testing.assert_array_equal(z[:,:,:,:2,:6],np.load('../confirmation/aggregate.npz')['held'][...,:4])
np.savez_compressed('aggregate.npz',z=z)
print('768 prior hashes, batches, losses, raw logits and summaries replayed exactly.')
