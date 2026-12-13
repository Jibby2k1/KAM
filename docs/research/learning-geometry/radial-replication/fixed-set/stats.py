from replay import *
import csv
labels='total within outside movement dot_within radial_within dot_outside radial_outside overlap moving_within moving_outside'.split()
def write(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
def load():
 gate()
 data=[]
 for i in range(36):
  with read(Path('receipts')/name(i)) as d,read(Path('../xpiececityteacher-v1/receipts')/name(i)) as ref:
   x=np.stack([d[f'score{j}'] for j in steps])
   assert x.shape==(7,533,16 if i//9%2 else 22) and np.isfinite(x).all()
   np.testing.assert_allclose(x[...,:16],np.stack([ref[f'score{j}'] for j in steps]),rtol=0,atol=1e-11)
   data.append(x)
 a=[]
 for start in (0,18):
  r,d=[np.stack(data[k:k+9]) for k in (start,start+9)]
  t=d[...,1]-r[...,1]
  w,o,m,u,v,j=np.moveaxis(r[...,16:],-1,0)
  mw=d[...,3]+d[...,14]-r[...,3]-r[...,14]
  mo=d[...,15]-r[...,15]
  for x,y in [(t,w+o),(w,(u+v)/2),(mw,w+m),(mo,o-m)]:
   np.testing.assert_allclose(x,y,atol=1e-11,rtol=0)
  assert (j>0).all() and (j<=1).all()
  a.append(np.stack([t,w,o,m,u,v,t-u,t-v,j,mw,mo],-1))
 np.testing.assert_array_equal(a[0][:,0],a[1][:,0])
 return np.split(np.stack(a),[257],axis=3)
def intervals(parts,months,N=200000):
 grid=np.unique(np.concatenate(months))
 assert len(grid)==104
 groups=[np.searchsorted(grid,m) for m in months]
 g=np.random.Generator(np.random.PCG64(49183))
 def weights(n,size):
  m=g.integers(0,n,size=(size,n))
  return np.bincount((m+np.arange(size)[:,None]*n).ravel(),minlength=n*size).reshape(size,n)
 sw=weights(9,N)
 mw=weights(104,N)
 counts=np.stack([np.bincount(ix,minlength=104) for ix in groups])
 while (bad:=(mw@counts.T==0).any(1)).any():mw[bad]=weights(104,bad.sum())
 draws=np.zeros((N,4))
 for i,(p,ix) in enumerate(zip(parts,groups)):
  z=p[:,:,-1,:,1:3].transpose(0,3,1,2)
  totals=np.stack([np.bincount(ix,s,minlength=104) for s in z.reshape(-1,len(ix))]).reshape(4,9,104)
  den=mw@counts[i]
  for h in range(0,N,5000):
   sl=slice(h,h+5000)
   draws[sl]+=np.einsum('ns,ksm,nm->nk',sw[sl],totals,mw[sl],optimize=True)/den[sl,None]/18
 return np.quantile(draws,[.025/4,1-.025/4],axis=0)
def main():
 parts=load()
 by=np.stack([p.mean(3) for p in parts])
 months=[np.load(c+'-month.npy') for c in ('seattlecitycouncil','longbeachcc')]
 lo,hi=intervals(parts,months)
 scores=[];starts=[];tests=[]
 for city,p in zip(['Seattle','Long Beach','Equal city'],[*by,by.mean(0)]):
  for i,k in enumerate('CL'):
   for h,step in enumerate(steps):
    b=p[i,:,h]
    scores.append(dict(city=city,arm=k,step=step,**dict(zip(labels,b.mean(0)))))
    for n,row in enumerate(b):starts.append(dict(city=city,arm=k,step=step,seed=n+46101,**dict(zip(labels,row))))
 for i,k in enumerate('CL'):
  for j in (1,2):
   t=len(tests)
   a=by[:,i,:,-1,j]
   s=a.mean(0);c=a.mean(1)
   ref=by[:,i,:,-1,2*j+2:2*j+4].mean((0,1))
   dec='gain' if lo[t]>0 and min(c)>0 and sum(s>0)>=8 else 'harm' if hi[t]<0 and max(c)<0 and sum(s<0)>=8 else 'unresolved'
   tests.append(dict(arm=k,term=labels[j],mean=s.mean(),lo=lo[t],hi=hi[t],positive=sum(s>0),seattle=c[0],longbeach=c[1],decision=dec,dot_ref=ref[0],radial_ref=ref[1],same_sign=bool((ref*s.mean()>0).all())))
 write('tests.csv',tests);write('scores.csv',scores);write('starts.csv',starts)
if __name__=='__main__':main()
