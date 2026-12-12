from pathlib import Path
import numpy as np
p=np.load('tokens.npz')
labels=p['y'].reshape(256,16,4)
tie=labels[0].sum(-1)==0
names=p['held'].reshape(2,256,16,4,38)[:,:,0,:,33:]
c=names[1,:,:,-1]
g=(c[:,:,None]==c[:,None,:])&np.triu(np.ones((4,4),bool),1)
assert (g.sum((1,2))==2).all()
i,a,b=np.where(g)
def summarize(x):
 z=x.reshape(6,256,16,4)*labels
 q=(z>0).all(2)
 return np.stack([(z>0).mean((2,3)),np.logaddexp(0,-z).mean((2,3)),q.mean(-1),(z[:,:,tie]>0).mean((2,3)),(z>0).all(3)[:, :,1:-1].mean(2)],-1).reshape(6,64,4,5).mean(2),q
hashes=[];results=[];joint=[];fit=[]
path=Path('receipts')
assert len(list(path.glob('pair*.npz')))==64
for cell in (0,2):
 for j in range(32):
  seed=1900+j
  log,=path.glob(f'slurm-*_{j//2}.out')
  part=log.read_text().split(f'start {seed} {cell}\n')[1].split('start ')[0]
  lines=[s.split() for s in part.splitlines() if s.startswith(('1 ','3 '))]
  assert len(lines)==12 and lines[0][2]==lines[6][2]
  hashes.append(lines[0][2])
  with np.load(path/f'pair{cell}_{seed}.npz') as f:
   rng=np.random.default_rng(seed+9900)
   idx=(4*np.stack([rng.permutation(4096) for _ in range(4)])[:,:,None]+np.arange(4)).reshape(1024,64)
   for v in f['idx']:np.testing.assert_array_equal(v,idx)
   for key in ['1','3']:
    z=f[key]
    assert np.isfinite(z).all() and np.isfinite(f['loss'+key]).all()
    d,h,t=np.split(z,3,axis=1)
    old,_=summarize(d)
    hard,q=summarize(h)
    results.append(np.stack([old,hard]))
    joint.append((q[:,i,a]&q[:,i,b]).reshape(6,64,8).mean(-1))
    fit.append(summarize(t)[0].mean(1))
assert hashes[:32]==hashes[32:] and len(set(hashes))==32
def pack(a):return np.stack(a).reshape(2,32,2,*a[0].shape)
np.savez_compressed('aggregate.npz',held=pack(results),pairs=pack(joint),fit=pack(fit))
print('128 fits, 32 starts matched across architectures and pooling, all batches and finite traces checked')
