from pathlib import Path
from collections import defaultdict
import hashlib,itertools,csv,numpy as np
def load(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 with np.load(p) as z:return dict(z)
def dump(p,rows):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def check():
 assert len(list(Path('receipts').glob('*.npz')))==126
 stats=defaultdict(list)
 for m,seed in itertools.product(['dot','radial'],range(46101,46110)):
  file=lambda a:f'{m}-{seed}-{a}.npz'
  B=load(Path('../xpieceaux-v1/receipts')/file('B'))
  for a in 'BLCSPEQFT':
   path=Path('../xpieceaux-v1/receipts' if a in 'FT' else 'receipts')/file(a)
   z=load(path)
   for k in (B if a=='B' else ['init','head']):np.testing.assert_array_equal(B[k],z[k])
   np.testing.assert_array_equal(B['rows'][0,0],z['rows'][0,0])
   assert z['rows'].shape==(2048,7) and np.isfinite(z['rows']).all()
   assert z['trace'].shape==(7,)
   if a not in 'BFT':assert float(z['offset_norm'])>0
   for j,s in enumerate(['XSum','arXiv']):
    for step in [1024,2048]:
     v=z[f'p{step}_{j}']
     assert v.shape==(64,4+int(a not in 'BFT')+int(a in 'PQ')) and np.isfinite(v).all() and v.min()>=0
     assert np.max(v[:,[1,3]])<=4800
     stats[m,s,step,a].append(v/4800)
 print('Verified 18 exact sentinel replays and all 126 new training records')
 return {k:np.stack(v) for k,v in stats.items()}
if __name__=='__main__':
 import sys
 stats=check()
 if '--score' not in sys.argv:sys.exit()
 scores=[]
 for (m,s,j,a),v in stats.items():
  values=v.mean((0,1))
  scores.append(dict(model=m,source=s,step=j,arm=a,nll=values[0],ppl=np.exp(values[0]),accuracy=values[1],probe_nll=values[2],probe_accuracy=values[3],zero=values[4] if len(values)>4 else '',true=values[5] if len(values)>5 else ''))
 dump('scores.csv',scores)
 rng=np.random.default_rng(48315)
 sw=rng.multinomial(9,np.ones(9)/9,60000)/9
 bw={s:rng.multinomial(64,np.ones(64)/64,60000)/64 for s in ('XSum','arXiv')}
 rows=[]
 for m,s in itertools.product(['dot','radial'],['XSum','arXiv']):
  for a,controls in [('L','BCS'),('P','BCSE'),('Q','PTBE')]:
   get=lambda arm:stats[m,s,2048,arm][:,:,0]
   for b in controls:
    d=get(b)-get(a)
    means=((sw@d)*bw[s]).sum(1)
    lo,hi=np.quantile(means,[.025/44,1-.025/44])
    wins=int((d.mean(1)>0).sum())
    rows.append(dict(model=m,source=s,candidate=a,control=b,saving=d.mean(),wins=wins,lo=lo,hi=hi,passed=bool(wins>=8 and lo>0)))
 assert len(rows)==44
 dump('tests.csv',rows)
 for a in 'LPQ':print(a,all(r['passed'] for r in rows if r['candidate']==a))
