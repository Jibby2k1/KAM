from pathlib import Path
import csv,sys,hashlib,numpy as np
ref=Path('../xpieceoutside-v1')
def read(path):
 assert hashlib.sha256(path.read_bytes()).hexdigest()==Path(str(path)+'.sha256').read_text().split()[0]
 with np.load(path) as f:return dict(f)
def write(p,rows):
 with open(p+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def load(m,a,i):
 name=f'{m}-{i}-{a}.npz'
 z=read(Path('receipts')/name);old=read(ref/'receipts'/name)
 for k,v in old.items():np.testing.assert_array_equal(v,z[k])
 return z
models=['dot','radial'];panels=['XSum','arXiv','C4'];arms='UMBL'
assert len(list(Path('receipts').glob('*.npz')))==72
fits={(m,a):[load(m,a,i) for i in range(46101,46110)] for m in models for a in arms}
print('72 checkpoint, training, initialization and evaluation replays passed')
if '--score' not in sys.argv:sys.exit()
counts={r['source']:float(r['count_loss']) for r in csv.DictReader(open(ref/'counts.csv'))}
rng=np.random.default_rng(48431)
sw=rng.multinomial(9,np.ones(9)/9,60000)/9
bs={s:rng.multinomial(48,np.ones(48)/48,60000)/48 for s in panels}
scores=[];tests=[];tails=[];groups=[];leverage=[]
N=48*4800
for j,s in enumerate(panels):
 totalbytes=int(np.load(ref/(s.lower()+'bytes.npy')).sum())
 for (m,a),z in fits.items():
  tag=dict(model=m,source=s,arm=a)
  v,h,g=[np.stack([r[k+str(j)] for r in z]) for k in ('sums','maxima','groups')]
  assert v.shape==(9,48,8) and h.shape==(9,48,4) and g.shape==(9,9,8)
  assert (v[:,:,0]==4800).all()
  for u in (g[:,:6],g[:,6:]):
   np.testing.assert_allclose(u.sum(1),v.sum(1),atol=1e-6,rtol=1e-8)
  np.testing.assert_allclose(v[:,:,1].mean(1)/4800,counts[s],atol=1e-12,rtol=0)
  c,d,b=[v[:,:,k]/4800 for k in (1,2,3)]
  scores.append(dict(**tag,count_nll=c.mean(),decoder_nll=d.mean(),mix_nll=b.mean(),ppl=np.exp(b.mean()),bpb=b.mean()*N/totalbytes/np.log(2)))
  for name,x in [('counts',c-b),('decoder',d-b)]:
   lo,hi=np.quantile(((sw@x)*bs[s]).sum(1),[.025/48,1-.025/48])
   wins=int((x.mean(1)>0).sum())
   tests.append(dict(**tag,against=name,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
   y=x.mean(0)
   for idx,block in enumerate(y):
    leverage.append(dict(**tag,against=name,block=idx,saving=block,without=(y.sum()-block)/47))
  for i in range(9):
   A,B,S,T=v[i,:,4:].sum(0);M,M2,P,Q=h[i].max(0)
   assert .5*A-.5*B-1e-6<=S<=.5*A+1e-6
   tails.append(dict(**tag,seed=i+46101,A=A,B=B,max_d=M,max_d2=M2,mean_d=A/N,drop_max_d=(A-M)/(N-1),drop_largest_block_d=(A-v[i,:,4].max())/(N-4800),max_gain_counts=P,max_gain_decoder=Q,drop_max_counts=(S-P)/(N-1),drop_max_decoder=(T-Q)/(N-1),bound_weight=min(.5,max(0,A/(2*B+1)))))
  for k,label in enumerate(['0','1','2-7','8-31','32+','first','absent','observed','first']):
   n,C,D,H=g[:,k,:4].mean(0)
   assert (g[:,k,0]==n).all() and n>0
   groups.append(dict(**tag,partition='pair' if k<6 else 'continuation',level=label,n=int(n),count_nll=C/n,decoder_nll=D/n,mix_nll=H/n,vs_counts=(C-H)/n,vs_decoder=(D-H)/n,contrib_counts=(C-H)/N,contrib_decoder=(D-H)/N))
for n,r in [('scores',scores),('tests',tests),('groups',groups),('tails',tails),('leverage',leverage)]:write(n,r)
for a in arms:
 for name in ['counts','decoder']:
  w=[r for r in tests if r['arm']==a and r['against']==name]
  print(a,name,sum(x['passed'] for x in w),[round(float(x['saving']),5) for x in w])
print('Qualifies L',all(r['passed'] for r in tests if r['arm']=='L'))
