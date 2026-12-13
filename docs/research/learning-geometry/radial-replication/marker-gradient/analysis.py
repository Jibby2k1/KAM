from pathlib import Path
import csv,numpy as np,hashlib,sys
def read(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 with np.load(p) as z:return dict(z)
def write(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def fit(m,i):
 arms='LHETO'
 def load(path,a):return read(Path(path)/f'{m}-{i}-{a}.npz')
 z={a:load('receipts',a) for a in arms}
 for a,path in [('L','gate'),('H','handoff')]:
  for k,v in load('../xpiece'+path+'-v1/receipts',a).items():np.testing.assert_array_equal(z[a][k],v)
 for a,r in z.items():
  for k in ['init','head']:assert r[k]==z['L'][k]
  assert r['rows'][0,0]==z['L']['rows'][0,0]
  for k,n in [('diag',8),('track',4),('rows',7)]:
   assert r[k].shape==(2048,n) and np.isfinite(r[k]).all()
  d=r['diag'];j=np.arange(2048)
  active={'H':j>=0,'L':j<0,'O':j>=0,'E':j<256,'T':j>=256}[a]
  np.testing.assert_allclose(d[:,0],active*.1,atol=1e-6)
  if a=='O':assert abs(d[:,1:3]).max()<1e-5
  np.testing.assert_allclose(d[:,3],d[:,4]+d[:,7],atol=1e-5,rtol=1e-5)
 for a,b in [('L','T'),('H','E')]:
  for k in ['boundary','adam']:assert z[a][k]==z[b][k]
  for k in ['rows','track']:np.testing.assert_array_equal(z[a][k][:256],z[b][k][:256])
 for k in ['boundary','adam']:assert len({str(z[a][k]) for a in 'LHO'})==3
 if '--base' in sys.argv:return z
 h=load('exact','H')
 for k,v in h.items():
  if k.startswith('p'):
   np.testing.assert_array_equal(v[:,[0,2,3,4]],z['H'][k][:,[5,2,3,4]])
  else:np.testing.assert_array_equal(v,z['H'][k])
 z['H']=h
 return z
data={m:[fit(m,i) for i in range(46101,46110)] for m in ('dot','radial')}
print('90 fits verified, 36 anchors and 36 optimizer/weight pairs, orthogonality and linearity passed')
if '--base' in sys.argv:sys.exit()
print('18 exact H evaluation replays verified')
if '--score' not in sys.argv:sys.exit()
rng=np.random.default_rng(48401)
sw=rng.multinomial(9,np.ones(9)/9,60000)/9
bs={s:rng.multinomial(64,np.ones(64)/64,60000)/64 for s in ('XSum','arXiv')}
scores=[];tests=[];train=[]
for m,models in data.items():
 for a in 'LHETO':
  for i,r in enumerate(models):
   d=r[a]['diag'];u=r[a]['track'];w=r[a]['rows']
   v=np.column_stack((u[:,0],u[:,2],w[:,2],d[:,3:7],w[:,3]))
   for j in range(0,2048,32):
    train.append(dict(model=m,arm=a,seed=46101+i,through=j+32,**dict(zip('length brier accuracy raw constant centered shifted cosine'.split(),v[j:j+32].mean(0,dtype=np.float64)))))
 for p,s in enumerate(bs):
  for step in (1024,2048):
   vals={a:np.stack([r[a][f'p{step}_{p}'] for r in models])/4800 for a in 'LHETO'}
   for a,v in vals.items():
    assert v.shape==(9,64,5) and np.isfinite(v).all()
    x=v.mean((0,1))
    scores.append(dict(model=m,source=s,arm=a,step=step,nll=x[0],ppl=np.exp(x[0]),accuracy=x[1],marker=x[3],zero=x[4]))
  L,H,E,T,O=[vals[a][:,:,0] for a in 'LHETO']
  for k,v in zip('E-L H-T T-L H-E H-O H-L O-L interaction'.split(),[E-L,H-T,T-L,H-E,H-O,H-L,O-L,H-E-T+L]):
   lo,hi=np.quantile(((sw@v)*bs[s]).sum(1),[.025/32,1-.025/32])
   n=int((v.mean(1)>0).sum())
   tests.append(dict(model=m,source=s,contrast=k,cost=v.mean(),lo=lo,hi=hi,wins=n,passed=bool(n>=8 and lo>0)))
write('scores',scores);write('tests',tests);write('training',train)
for k in dict.fromkeys(r['contrast'] for r in tests):
 rows=[r for r in tests if r['contrast']==k]
 print(k,sum(r['passed'] for r in rows),[round(r['cost']*1000,3) for r in rows])
