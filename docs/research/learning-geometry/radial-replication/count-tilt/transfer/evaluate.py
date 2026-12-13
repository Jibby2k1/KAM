from pathlib import Path
import hashlib,numpy as np,csv
def write(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def load(m,i,a):
 name=f'{m}-{i}-{a}.npz'
 def checked(p):
  assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
  with np.load(p) as r:return dict(r)
 old=checked(Path('../xpieceresid-v1/receipts')/name)
 new=checked(Path('receipts')/name)
 for k in old:
  if not k.startswith('panel'):np.testing.assert_array_equal(new[k],old[k])
 return new
def counts():
 import sys
 sys.path.insert(0,'../xpieceresid-v1')
 from independent import context_reference
 w=np.concatenate([np.load('../xradial-scale-v1/'+k+'fit.npy')[-16384:] for k in ('news','med')]).astype(np.int64)
 return {s:context_reference(w,np.load(s+'.npy').astype(np.int64)).reshape(2,32,4800).mean(-1) for s in sources}
sources=['wire','reviews']
c=counts()
rng=np.random.default_rng(48561)
sw=rng.multinomial(9,np.ones(9)/9,100000)/9
bs={s:rng.multinomial(32,np.ones(32)/32,100000)/32 for s in sources}
scores=[];tests=[]
for m in ['dot','radial']:
 fits=[load(m,i,'L') for i in range(46101,46110)]
 for j,s in enumerate(sources):
  v=np.stack([f['panel'+str(j)] for f in fits])
  assert v.shape==(9,32,7) and np.isfinite(v).all()
  d={k:v[:,:,i] for i,k in enumerate(['C','L','A','Half','Static','Gate','Alt'])}
  for i,k in enumerate(['C','A']):
   np.testing.assert_allclose(d[k],np.tile(c[s][i],(9,1)),rtol=0,atol=1e-6)
  assert np.all(d['Half']<=(d['C']+d['L'])/2+1e-10)
  tag=dict(model=m,source=s)
  for a,x in d.items():
   scores.append(dict(**tag,arm=a,nll=x.mean(),ppl=np.exp(x.mean())))
  for a,b in [('Half','C'),('Half','L'),('Gate','Static'),('Gate','Half'),('Gate','Alt'),('Static','Half'),('Alt','Static')]:
   x=d[b]-d[a]
   lo,hi=np.quantile(((sw@x)*bs[s]).sum(1),[.025/44,1-.025/44])
   wins=int((x.mean(1)>0).sum())
   tests.append(dict(**tag,arm=a,against=b,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
  print(m,s,' '.join(f'{a}={np.exp(x.mean()):.2f}' for a,x in d.items()))
write('scores',scores);write('tests',tests)
for a in ['Half','Gate','Static','Alt']:print(a,sum(r['passed'] for r in tests if r['arm']==a))
