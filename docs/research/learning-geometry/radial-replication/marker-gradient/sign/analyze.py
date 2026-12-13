import csv,hashlib,numpy as np
from pathlib import Path
def read(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 with np.load(p) as f:return dict(f)
def export(n,r):
 with open(n+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=r[0],lineterminator='\n');w.writeheader();w.writerows(r)
allfits={}
for m in ('dot','radial'):
 for a in 'LH':
  for seed in range(46101,46110):
   name=f'{m}-{seed}-{a}.npz'
   z=read(Path('receipts')/name)
   old=read(Path('../xpieceinterf-v1/receipts')/name)
   for k,v in old.items():np.testing.assert_array_equal(v,z[k])
   c=z['cert'];assert c.shape==(2048,7) and np.isfinite(c).all()
   s,t,b,l,r,sh,f=c.T
   assert min(s)>0 and min(f)>0 and min(b)>=0
   np.testing.assert_allclose(t,1,rtol=1e-10)
   assert ((r-1)**2<=b+1e-10).all() and (b<=l+1e-10).all()
   assert not np.any((b<1)&(r<=0))
   np.testing.assert_allclose(np.stack([r,sh],1),z['diag'][:,5:7],atol=1e-5,rtol=1e-5)
   np.testing.assert_allclose(b,4800*f*z['track'][:,2],rtol=.0001,atol=1e-8)
   np.testing.assert_allclose(l,2400*f*z['rows'][:,1],rtol=.0001,atol=1e-8)
   allfits[m,a,seed]=z
print('36 exact replays, 73728 double-precision identity and sign checks passed')
rows=[];curves=[]
for (m,a,seed),z in allfits.items():
 for broad,ranges in [(True,[(0,32),(32,128),(128,256),(256,512),(512,2048)]),(False,[(i,i+16) for i in range(0,2048,16)])]:
  for i,j in ranges:
   s,t,b,l,r,sh,f=z['cert'][i:j].T
   obj=dict(model=m,arm=a,seed=seed,start=i+1,end=j,n=j-i,square_ok=int(sum(b<1)),log_ok=int(sum(l<1)),wrong=int(sum(r<=0)),shift_wrong=int(sum(sh<=0)),ratio=r.mean(),shift=sh.mean(),median_radius=np.median(np.sqrt(b)),median_log_radius=np.median(np.sqrt(l)),length=z['track'][i:j,0].mean(dtype=float),brier=z['track'][i:j,2].mean(dtype=float))
   (rows if broad else curves).append(obj)
export('periods',rows)
for m in ('dot','radial'):
 for a in 'LH':
  for j in [32,128,256,512,2048]:
   v=[z for z in rows if (z['model'],z['arm'],z['end'])==(m,a,j)]
   print(m,a,j,*[round(np.mean([r[k]/r['n'] for r in v])*100,2) for k in ('square_ok','log_ok','wrong','shift_wrong')],*[round(np.mean([r[k] for r in v]),4) for k in ('ratio','shift','length')])
out=[]
for m in ('dot','radial'):
 for a in 'LH':
  for j in range(16,2049,16):
   v=[z for z in curves if (z['model'],z['arm'],z['end'])==(m,a,j)]
   out.append(dict(model=m,arm=a,end=j,**{k:np.mean([r[k] for r in v])/(16 if k in ('square_ok','log_ok','wrong','shift_wrong') else 1) for k in list(v[0])[6:]}))
export('curves',out)
