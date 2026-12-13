import numpy as np,hashlib,csv,sys,itertools
from pathlib import Path
def load(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 with np.load(p) as z:return dict(z)
def write(p,rows):
 with open(p+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def fit(m,i):
 path=lambda a:f'{m}-{i}-{a}.npz'
 z={a:load(Path('receipts')/path(a)) for a in 'QWHDR'}
 prior={a:load(Path('../xpiecegate-v1/receipts')/path(a)) for a in 'QBL'}
 for k,v in prior['Q'].items():np.testing.assert_array_equal(v,z['Q'][k])
 for a,r in z.items():
  for k in ('head','init'):np.testing.assert_array_equal(r[k],prior['B'][k])
  assert r['track'].shape==(2048,4) and np.isfinite(r['track']).all()
  assert r['rows'].shape==(2048,7) and np.isfinite(r['rows']).all()
  np.testing.assert_array_equal(r['rows'][0,0],prior['B']['rows'][0,0])
  for p,j in itertools.product(range(2),(1024,2048)):
   v=r[f'p{j}_{p}'];assert v.shape==(64,6) and v.min()>=0 and np.isfinite(v).all()
 for a,b in [('Q','D'),('W','H')]:
  np.testing.assert_array_equal(z[a]['boundary'],z[b]['boundary'])
  for k in ('rows','track'):np.testing.assert_array_equal(z[a][k][:256],z[b][k][:256])
 assert len({str(z[a]['boundary']) for a in 'QWR'})==3
 z.update({a:prior[a] for a in 'BL'})
 return z
if __name__=='__main__':
 assert len(list(Path('receipts').glob('*.npz')))==90
 data={m:[fit(m,i) for i in range(46101,46110)] for m in ('dot','radial')}
 print('90 fits and 18 Q replays passed, including 36 paired boundary checks')
 if '--score' not in sys.argv:sys.exit()
 rng=np.random.default_rng(48331)
 sw=rng.multinomial(9,np.ones(9)/9,60000)/9
 bs={s:rng.multinomial(64,np.ones(64)/64,60000)/64 for s in ('XSum','arXiv')}
 rows=[];tests=[];training=[]
 for m,models in data.items():
  for a in 'QWHDR':
   v=np.stack([r[a]['track'] for r in models]);acc=np.stack([r[a]['rows'][:,:,] for r in models])
   for j in range(0,2048,16):
    norm,prob,brier,grad=v[:,j:j+16].mean((0,1))
    training.append(dict(model=m,arm=a,through=j+16,offset=norm,prob=prob,brier=brier,grad=grad,accuracy=acc[:,j:j+16,2].mean()))
  for p,src in enumerate(('XSum','arXiv')):
   for step in (1024,2048):
    d={k:np.stack([r[k][f'p{step}_{p}'] for r in models])/4800 for k in 'QWHDRBL'}
    for k,v in d.items():
     x=v.mean((0,1))
     rows.append(dict(model=m,arm=k,source=src,step=step,nll=x[0],ppl=np.exp(x[0]),accuracy=x[1],marker=x[3],zero=x[4] if len(x)>4 else '',true=x[5] if len(x)>5 else ''))
   Q,W,H,D,R,B,L=(d[k][:,:,0] for k in 'QWHDRBL')
   for label,val in [('W-Q',Q-W),('W-R',R-W),('W-B',B-W),('H-D',D-H),('D-Q',Q-D),('H-W',W-H),('interaction',Q-W-D+H),('Htrue-L',L-d['H'][:,:,5])]:
    lo,hi=np.quantile(((sw@val)*bs[src]).sum(1),[.025/32,1-.025/32])
    wins=int((val.mean(1)>0).sum())
    tests.append(dict(model=m,source=src,contrast=label,saving=val.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
 assert len(tests)==32
 write('scores',rows);write('trajectory',training);write('tests',tests)
 print('Common early benefit',all(r['passed'] for r in tests if r['contrast'].startswith('W-')))
