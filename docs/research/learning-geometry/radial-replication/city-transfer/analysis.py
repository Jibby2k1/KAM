from replay import *
import csv
arms='CNABD'
labels='raw cal accuracy logrank mrr topchange rankchange slack offset rare rare_cal rare_rank common_cal common_rank'.split()
cities=['Seattle','Long Beach']
def save(p,rows):
 with open(p+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def main():
 gate()
 data=[]
 for i in range(45):
  with read(Path('receipts')/name(i)) as d:
   data.append(np.stack([d[f'score{j}'] for j in steps]))
 v=np.stack(data).reshape(5,9,7,533,14)
 assert np.isfinite(v).all()
 for j,k,h in [(1,3,7),(0,1,8),(1,10,12),(3,11,13)]:np.testing.assert_allclose(v[...,j],v[...,k]+v[...,h],atol=1e-12,rtol=0)
 for i in range(1,4):np.testing.assert_array_equal(v[i,:,0],v[0,:,0])
 parts=np.split(v,[257],axis=3)
 by=np.stack([a.mean(3) for a in parts])
 joint=by.mean(0)
 scores=[];starts=[]
 for p,u in zip(cities+['Equal city'],[*by,joint]):
  for i,k in enumerate(arms):
   for j,step in enumerate(steps):
    a=u[i,:,j].mean(0)
    scores.append(dict(city=p,arm=k,step=step,ppl=np.exp(a[1]),**dict(zip(labels,a))))
    for h,b in enumerate(u[i,:,j]):starts.append(dict(city=p,arm=k,step=step,seed=46101+h,cal=b[1],logrank=b[3]))
 save('scores',scores);save('starts',starts)
 months=[np.load(c+'-month.npy') for c in ('seattlecitycouncil','longbeachcc')]
 grid=np.unique(np.concatenate(months))
 assert len(grid)==104
 groups=[np.searchsorted(grid,m) for m in months]
 tests=[];N=200000;g=np.random.default_rng(49402)
 def weights(n,size):
  m=g.integers(0,n,size=(size,n))
  return np.bincount((m+np.arange(size)[:,None]*n).ravel(),minlength=n*size).reshape(size,n)
 sw=weights(9,N);mw=weights(104,N)
 counts=np.stack([np.bincount(ix,minlength=104) for ix in groups])
 while True:
  bad=(mw@counts.T==0).any(1)
  if not bad.any():break
  mw[bad]=weights(104,bad.sum())
 keys=[(arms.index(x),arms.index(y),k) for x,y in ['CD','CN','BA','ND'] for k in [1,3]]
 samples=np.zeros((N,8))
 for i,(p,ix) in enumerate(zip(parts,groups)):
  z=np.stack([p[x,:,-1,:,k]-p[y,:,-1,:,k] for x,y,k in keys])
  totals=np.stack([np.bincount(ix,s,minlength=104) for s in z.reshape(-1,len(ix))]).reshape(8,9,104)
  den=mw@counts[i]
  for h in range(0,N,5000):
   sl=slice(h,h+5000)
   samples[sl]+=np.einsum('ns,ksm,nm->nk',sw[sl],totals,mw[sl],optimize=True)/den[sl,None]/18
 lo,hi=np.quantile(samples,[.025/8,1-.025/8],axis=0)
 for i,(a,b,k) in enumerate(keys):
  diff=by[:,a,:,-1,k]-by[:,b,:,-1,k]
  u=diff.mean(0);cm=diff.mean(1)
  decision='win' if hi[i]<0 and sum(u<0)>=8 and max(cm)<0 else 'loss' if lo[i]>0 and sum(u>0)>=8 and min(cm)>0 else 'unresolved'
  key=arms[a]+arms[b]+'_'+labels[k]
  tests.append(dict(metric=key,estimate=u.mean(),lo=lo[i],hi=hi[i],wins=sum(u<0),decision=decision,seattle=cm[0],longbeach=cm[1]))
  print(key,np.round(np.r_[u.mean(),lo[i],hi[i],cm]*1000,4),sum(u<0),decision)
 save('tests',tests)
if __name__=='__main__':main()
