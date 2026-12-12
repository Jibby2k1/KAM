from pathlib import Path
import numpy as np
data=np.load('tokens.npz')
labels=data['label'].reshape(-1,16)
mask=1<<(3-(np.arange(512)%4))
opp=np.arange(16)[None,:]^mask[:,None]
assert np.array_equal(np.take_along_axis(labels,opp,axis=1),-labels)
def measure(z):
 held=z[:,:8192].reshape(6,512,16)
 margin=held*labels
 delta=(held-np.take_along_axis(held,opp[None],axis=2))*labels
 a=np.stack([(margin>0).mean(2),np.logaddexp(0,-margin).mean(2),(margin>0).all(2),(delta>0).mean(2),(delta>0).all(2)],-1).reshape(6,32,16,5).mean(2)
 b=np.stack([(z[:,8192:24576]*data['fy']>0).mean(1),(z[:,24576:]*data['y']>0).mean(1)],-1)
 return a,b
allx=[];fit=[]
for i in range(18):
 seed=1610+i%9
 path=Path('receipts')
 log,=path.glob(f'slurm-*_{i}.out')
 rows=[l.split() for l in log.read_text().splitlines() if l.startswith(('0 ','1 '))]
 assert len(rows)==12 and rows[0][2]==rows[6][2]
 if i>=9:
  prior,=path.glob(f'slurm-*_{i-9}.out')
  assert rows[0][2] in prior.read_text()
 with np.load(path/f'pair{2*(i//9)}_{seed}.npz') as a:
  assert np.isfinite(a['loss0']).all() and np.isfinite(a['loss1']).all()
  np.testing.assert_array_equal(a['idx'],np.random.default_rng(seed+9900).integers(16384,size=(1024,64)))
  np.testing.assert_array_equal(a['0'][0,:24576],a['1'][0,:24576])
  for j in '01':
   assert np.isfinite(a[j]).all()
   x,b=measure(a[j]);allx.append(x);fit.append(b)
z=np.array(allx).reshape(2,9,2,6,32,5)
fit=np.array(fit).reshape(2,9,2,6,2)
np.savez('aggregate.npz',held=z,fit=fit)
print('18 runs, 36 fits, paired initial logits, parameter hashes and all 1024 batches matched')
rng=np.random.default_rng(56219)
w=rng.multinomial(9,np.ones(9)/9,size=20000)/9
v=rng.multinomial(32,np.ones(32)/32,size=20000)/32
print('accuracy, loss, perfect, flip sign, uniform sign, fit all-pattern accuracy, fit row accuracy')
for i in range(2):
 d=z[i,:,1,-1,:,2]-z[i,:,0,-1,:,2]
 draws=np.einsum('bs,bf,sf->b',w,v,d)
 print(np.concatenate([z[i].mean((0,3)),fit[i].mean(0)],-1).round(5))
 print('gain',d.mean(),np.quantile(draws,[.0125,.9875]))
