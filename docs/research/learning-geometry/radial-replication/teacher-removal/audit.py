import numpy as np,csv
from replay import gate,steps,read
from pathlib import Path
gate()
v={}
for arch in ('dot','radial'):
 for obj in 'LC':
  arr=[]
  for seed in range(46101,46110):
   with read(Path('receipts')/f'{arch}-{seed}-{obj}.npz') as f:
    arr.append(np.stack([f['score'+str(step)] for step in steps]))
  x=np.stack(arr)
  for j in (0,1,3,7,14,15):assert (x[...,j]>=-1e-10).all()
  np.testing.assert_allclose(x[...,1],x[...,3]+x[...,14]+x[...,15],rtol=0,atol=1e-11)
  assert ((x[...,2]<=x[...,4])&(x[...,4]<=1)).all()
  v[arch+'-'+obj]=(x[:,:,:257].mean(2)+x[:,:,257:].mean(2))/2
rows=list(csv.DictReader(open('tests.csv')))
for row in rows:
 key,metric=row['metric'].rsplit('_',1)
 k=dict(cal=1,logrank=3)[metric]
 r,d,l,t=[v[a][:,-1,k] for a in ['radial-C','dot-C','radial-L','dot-L']]
 vec={'radial-dot_L':l-t,'interaction':(r-l)-(d-t),'C-L_radial':r-l,'C-L_dot':d-t}[key]
 assert np.isclose(vec.mean(),float(row['estimate']),atol=1e-12,rtol=0)
 assert sum(vec<0)==int(row['wins'])
for row in csv.DictReader(open('scores.csv')):
 if row['city']!='Equal city':continue
 x=v[row['arm']][:,steps.index(int(row['step']))].mean(0)
 assert np.isclose(np.exp(x[1]),float(row['ppl']),rtol=1e-12)
 assert np.isclose(np.exp(x[0]),float(row['raw_ppl']),rtol=1e-12)
assert len(rows)==8
print('Checked 8 estimates and paired signs, 28 calibrated and raw perplexities, all window decompositions.')
