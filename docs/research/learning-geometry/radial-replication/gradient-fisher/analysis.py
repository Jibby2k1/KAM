import numpy as np,hashlib,csv
from pathlib import Path
def read(p):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(str(p)+'.sha256').read_text().split()[0]
 return np.load(p)
def save(p,rows):
 with open(p+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 rows=[];scores=[];effects={}
 for arm in 'IR':
  vals=[]
  for s in range(46101,46110):
   p=Path('receipts')/f'radial-{s}-{arm}.npz'
   with read(p) as d,read(Path('../xpieceturnadam-v1')/p) as prev:
    assert set(d.files)==set(prev.files)|{'effects'}
    for key in prev.files:
     a,b=d[key],prev[key]
     assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    z=d['effects']
    assert z.shape==(16,7,3) and np.isfinite(z).all() and (z[:,:,:2]>0).all()
    vals.append(z)
    for i,step in enumerate(range(1568,2049,32)):
     for h,(k,f,n) in enumerate(z[i]):
      rows.append(dict(arm=arm,seed=s,step=step,edit=['F','S1','S2','S3','S4','V','W'][h],kl=k,fisher=f,nll=n))
  z=np.stack(vals)
  print(arm,'max fisher relative error',np.max(abs(z[:,:,:,1]/z[:,:,:,0]-1)))
  F,S,V,W=z[:,:,0].mean(1),z[:,:,1:5].mean((1,2)),z[:,:,5].mean(1),z[:,:,6].mean(1)
  for key,v in zip('FSVW',[F,S,V,W]):
   print(arm,key,'means',v.mean(0),'negative NLL',sum(v[:,2]<0))
   for j,(k,f,n) in enumerate(v):scores.append(dict(arm=arm,seed=j+46101,edit=key,kl=k,fisher=f,nll=n))
  effects[arm+'_FS']=np.log(F[:,0]/S[:,0])
  effects[arm+'_WV']=np.log(W[:,0]/V[:,0])
 save('effects',rows);save('scores',scores)
 ix=np.random.default_rng(49301).integers(0,9,(200000,9))
 tests=[]
 for key in ['I_FS','R_FS','I_WV','R_WV']:
  u=effects[key]
  lo,hi=np.quantile(u[ix].mean(1),[.025/4,1-.025/4])
  decision='win' if lo>0 and sum(u>0)>=8 else 'loss' if hi<0 and sum(u<0)>=8 else 'unresolved'
  tests.append(dict(metric=key,estimate=u.mean(),lo=lo,hi=hi,wins=sum(u>0),decision=decision))
  print(key,np.exp([u.mean(),lo,hi]),sum(u>0),decision)
 save('tests',tests)
if __name__=='__main__':main()
