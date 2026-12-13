import sys,hashlib,csv,numpy as np
from pathlib import Path
def read(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 with np.load(p) as z:return dict(z)
def write(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
arms='BLSTUM';sources=['XSum','arXiv','C4'];models=['dot','radial']
assert len(list(Path('receipts').glob('*.npz')))==108
def check(m,i):
 z={}
 for a in arms:
  name=f'{m}-{i}-{a}.npz'
  z[a]=r=read(Path('receipts')/name)
  assert r['rows'].shape==(2048,7) and np.isfinite(r['rows']).all()
  assert len(set(r['trace']))==7
  for k in ['init','head']:assert r[k]==z['B'][k]
  if a in 'BLST':
   d='xpieceinterf-v1' if a=='T' else 'xpiecegate-v1'
   old=read(Path('..')/d/'receipts'/name)
   for k in ['rows','init','head','trace']:np.testing.assert_array_equal(old[k],r[k])
  for step in (1024,2048):
   for p in range(3):
    v=r[f'p{step}_{p}']
    assert v.shape==(48,4 if a in 'BU' else 5) and v.min()>=0 and np.isfinite(v).all()
    assert (v[:,[1,3]]<=4800).all()
 for group in ['BLST','UM']:
  for a in group:np.testing.assert_array_equal(z[a]['rows'][0],z[group[0]]['rows'][0])
 np.testing.assert_array_equal(z['L']['rows'][:256],z['T']['rows'][:256])
 assert len({str(z[a]['trace'][-1]) for a in arms})==6
 return z
data={m:[check(m,i) for i in range(46101,46110)] for m in models}
print('108 training identities, 72 prior training replays and 18 switch histories passed')
if '--score' not in sys.argv:sys.exit()
rows=[];tests=[];meta=[]
rng=np.random.default_rng(48413)
sw=rng.multinomial(9,[1/9]*9,60000)/9
bs={s:rng.multinomial(48,[1/48]*48,60000)/48 for s in sources}
def test(m,s,k,v):
 lo,hi=np.quantile(((sw@v)*bs[s]).sum(1),[.025/57,1-.025/57])
 wins=int((v.mean(1)>0).sum())
 tests.append(dict(model=m,source=s,contrast=k,saving=v.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
for p,s in enumerate(sources):
 b=np.load(s.lower()+'bytes.npy');mask=np.load(s.lower()+'-span.npy')>1
 assert len(b)==1536 and mask.shape==(1536,150)
 meta.append(dict(source=s,articles=len(b),bytes=int(b.sum()),targets=mask.size,marked=int(mask.sum())))
 final={}
 for m in models:
  for a in arms:
   for step in [1024,2048]:
    v=np.stack([z[a][f'p{step}_{p}'] for z in data[m]])/4800
    x=v.mean((0,1))
    rows.append(dict(model=m,source=s,arm=a,step=step,nll=x[0],ppl=np.exp(x[0]),accuracy=x[1],marker=x[3],zero='' if len(x)==4 else x[4],bpb=x[0]*mask.size/b.sum()/np.log(2)))
   final[m,a]=v[:,:,0]
  B,L,S,T,U,M=[final[m,a] for a in arms]
  for name,v in zip('L-B L-S L-U L-M M-U L-T B-U interaction'.split(),[B-L,S-L,U-L,M-L,U-M,T-L,U-B,B-L-U+M]):test(m,s,name,v)
 for a in 'UML':test('radial-vs-dot',s,a,final['dot',a]-final['radial',a])
assert len(tests)==57 and len(rows)==72
write('scores',rows);write('tests',tests);write('panels',meta)
for k in dict.fromkeys(r['contrast'] for r in tests):
 z=[r for r in tests if r['contrast']==k]
 print(k,sum(r['passed'] for r in z),'/',len(z),' '.join(f"{r['saving']*1e3:.2f}"+('*' if r['passed'] else '') for r in z))
