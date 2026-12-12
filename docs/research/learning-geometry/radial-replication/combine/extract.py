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
for j in range(18):
 seed=1810+j%9
 path=Path('receipts')
 log,=path.glob(f'slurm-*_{j}.out')
 lines=[s.split() for s in log.read_text().splitlines() if s.startswith(('0 ','1 ','2 ','3 '))]
 assert len(lines)==24 and len(set(l[2] for l in lines if l[1]=='0'))==1
 hashes.append(lines[0][2])
 with np.load(path/f'pair{2*(j//9)}_{seed}.npz') as f:
  rng=np.random.default_rng(seed+9900)
  idx=(4*np.stack([rng.permutation(4096) for _ in range(4)])[:,:,None]+np.arange(4)).reshape(1024,64)
  for v in f['idx']:np.testing.assert_array_equal(v,idx)
  for k in range(4):
   z=f[str(k)]
   assert np.isfinite(z).all() and np.isfinite(f['loss'+str(k)]).all()
   if k%2:np.testing.assert_array_equal(z[0,:32768],f[str(k-1)][0,:32768])
   d,h,t=np.split(z,3,axis=1)
   old,_=summarize(d)
   hard,q=summarize(h)
   results.append(np.stack([old,hard]))
   joint.append((q[:,i,a]&q[:,i,b]).reshape(6,64,8).mean(-1))
   fit.append(summarize(t)[0].mean(1))
assert hashes[:9]==hashes[9:] and len(set(hashes))==9
def pack(a):return np.stack(a).reshape(2,9,2,2,*a[0].shape)
np.savez_compressed('aggregate.npz',held=pack(results),pairs=pack(joint),fit=pack(fit))
print('72 fits, matched starts, conditionally identical initial held logits, all batches matched and finite traces')
