from pathlib import Path
import numpy as np
p=np.load('tokens.npz')
y=p['label'].reshape(128,4,16)
s=y.sum(1)
assert (s==s[0]).all()
tie=s[0]==0
nontrivial=abs(s[0])!=4
assert tie.sum()==6 and nontrivial.sum()==14
def metrics(raw):
 z=raw[:,:8192].reshape(6,128,4,16)
 m=z*y
 t=raw[:,9216:]*p['y']
 assert t.shape==(6,16384)
 byquery=(m>0).all(-1).mean(-1)
 byrecord=(m>0).all(2)[:,:,nontrivial].mean(2)
 majority=((np.sign(z)==np.sign(s[:,None]))[:,:,:,~tie]).mean((2,3))
 tied=(m[:,:,:,tie]>0).mean((2,3))
 return np.stack([(m>0).mean((2,3)),np.logaddexp(0,-m).mean((2,3)),byquery,byrecord,majority,tied],-1).reshape(6,32,4,6).mean(2),np.stack([(t>0).mean(1),(t>0).reshape(6,256,16,4).all(2).mean((1,2)),np.logaddexp(0,-t).mean(1)],1)
held=[];fit=[];hashes=[]
for j in range(18):
 root=Path('receipts');log,=root.glob(f'slurm-*_{j}.out')
 rows=[l.split() for l in log.read_text().splitlines() if l.startswith(('0 ','1 '))]
 assert len(rows)==12 and rows[0][2]==rows[6][2]
 hashes.append(rows[0][2])
 seed=1720+j%9
 with np.load(root/f'pair{2*(j//9)}_{seed}.npz') as f:
  np.testing.assert_array_equal(f['0'][0],f['1'][0])
  ix=f['idx']
  assert np.all(np.sort(ix.reshape(8,-1))==np.arange(16384))
  assert np.all(ix[1].reshape(-1,4)//4==ix[1].reshape(-1,4)[:,:1]//4)
  if j>=9:
   with np.load(root/f'pair0_{seed}.npz') as other:np.testing.assert_array_equal(ix,other['idx'])
  for arm in '01':
   assert np.isfinite(f[arm]).all() and np.isfinite(f['loss'+arm]).all()
   a,b=metrics(f[arm]);held.append(a);fit.append(b)
assert len(set(hashes))==9 and hashes[:9]==hashes[9:]
print('36 fits verified, matched starts, paired initial logits, batches identical across architectures, all four epochs complete')
z=np.array(held).reshape(2,9,2,6,32,6)
fit=np.array(fit).reshape(2,9,2,6,3)
np.savez_compressed('aggregate.npz',held=z,fit=fit)
rng=np.random.default_rng(65014)
w=rng.multinomial(9,np.ones(9)/9,size=20000)/9
v=rng.multinomial(32,np.ones(32)/32,size=20000)/32
print('held accuracy, loss, perfect by query, perfect by nontrivial context, majority agreement, tie accuracy, fit accuracy, fit perfect by query, fit loss')
for i in range(2):
 d=z[i,:,1,-1,:,2]-z[i,:,0,-1,:,2]
 draws=np.einsum('bs,bf,sf->b',w,v,d)
 print(np.concatenate([z[i].mean((0,3)),fit[i].mean(0)],-1).round(5))
 print('gain',d.mean(),np.quantile(draws,[.0125,.9875]))
