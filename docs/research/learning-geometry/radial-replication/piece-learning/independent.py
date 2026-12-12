from analyze import *
from pathlib import Path
import hashlib
for h in range(2):
 for i in range(9):
  key=f'pair{h*2}_{31501+i}.npz'
  path=Path('../xpiecerate-v1/receipts')/key
  assert hashlib.sha256(path.read_bytes()).hexdigest()==Path(str(path)+'.sha256').read_text().split()[0]
  with np.load(path) as r:
   for k,source in enumerate(('xsum','arxiv')):
    c=np.load(source+'-span.npy')[:512]>0
    lag=np.zeros_like(c);lag[:,1:]=c[:,:-1]
    for m in range(2):
     loss0=r[f'{m*3}_{2+k}'][:512,:,0]
     for event,mask in enumerate((~c&~lag,~c&lag,c&~lag,c&lag)):
      actual=(loss0*mask).reshape(64,-1).sum(-1,dtype=float)
      np.testing.assert_allclose(actual,a['sums'][h,i,-1,k,m,m,m,m,:,event],rtol=1e-11,atol=1e-10)
print('All final native per-event totals independently matched old losses in 18,432 blocks across conditions and events.')
