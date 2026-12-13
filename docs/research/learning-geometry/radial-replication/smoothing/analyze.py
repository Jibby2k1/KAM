from pathlib import Path
import csv,numpy as np
steps=(0,32,128,512,1024,1536,2048)
metrics='raw cal acc logrank mrr topchange rankchange slack offset'.split()
names=[a+'-'+k for a in ['dot','radial'] for k in 'LCUP']
contrasts=[(a+'-'+x,a+'-'+y) for a in ['dot','radial'] for x,y in ['UC','PC','UL']]+[('radial-U','dot-U')]
def save(name,rows):
 with open(name+'.csv','w') as f:
  out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def read(name,seed):
 arch,k=name.split('-')
 file=f'{arch}-{seed}-{k}.npz'
 old=Path('../xpiecerank-v1')
 base=old if k in 'LC' else Path('.')
 with np.load(base/'receipts'/file) as d,np.load(Path('../xpiecemarginal-v1/receipts')/file) as ref:
  for v in ['trace','rows','init','head']:np.testing.assert_array_equal(d[v],ref[v])
  for j in (0,1024,2048):
   assert d[f'dev{j}'][0]==ref[f'scale{j}']
   for i in range(5):
    score=d[f'score{j}'][i]
    prior=ref[f'cal{j}_{i}'][:8]/4800
    np.testing.assert_allclose(score[:,1],prior[:,0],atol=3e-6,rtol=0)
    np.testing.assert_allclose(score[:,2],prior[:,1],atol=1/4800+1e-12,rtol=0)
  text=np.stack([d[f'score{j}'] for j in steps])
  if k in 'LC':
   with np.load(old/'transfer/receipts'/file) as t:
    for j in steps:np.testing.assert_array_equal(t[f'dev{j}'],d[f'dev{j}'])
    speech=np.stack([t[f'score{j}'] for j in steps])
  else:speech=np.stack([d[f'held{j}'] for j in steps])
  for a in (text,speech):
   assert np.isfinite(a).all() and a[...,7].min()>=0
   np.testing.assert_allclose(a[...,1],a[...,3]+a[...,7],rtol=0,atol=1e-12)
   np.testing.assert_allclose(a[...,0],a[...,1]+a[...,8],rtol=0,atol=1e-12)
  return text,speech
def weights(panel,seed,N=180000):
 rng=np.random.default_rng(seed)
 starts=rng.multinomial(9,[1/9]*9,N)
 if panel=='text':
  for _ in range(5):yield starts,rng.multinomial(8,[1/8]*8,N)/8
 else:
  months=[np.load(c+'-month.npy') for c in ['denver','king','alameda']]
  all_m=np.unique(np.concatenate(months));assert len(all_m)==104
  pos=[np.searchsorted(all_m,m) for m in months]
  counts=np.stack([np.bincount(p,minlength=104) for p in pos])
  w=rng.multinomial(104,[1/104]*104,N).astype(np.int16)
  while True:
   den=w@counts.T
   bad=(den==0).any(1)
   if not bad.any():break
   w[bad]=rng.multinomial(104,[1/104]*104,bad.sum())
  for i,p in enumerate(pos):yield starts,(w,p,den[:,i])
def main():
 tape={n:[read(n,i) for i in range(46101,46110)] for n in names}
 print('72 fits checked against original training arrays and 504 checkpoint hashes')
 tests=[];rows=[];detail=[]
 for index,panel in enumerate(['text','speech']):
  data={n:np.stack([r[index] for r in v]) for n,v in tape.items()}
  for n,a in data.items():np.testing.assert_array_equal(a[:,0],data[n.split('-')[0]+'-L'][:,0])
  groups=['wire','reviews','xsum','arxiv','c4'] if index==0 else ['denver','king','alameda']
  def split(a):return [a[:,:,i] for i in range(5)] if not index else np.split(a,[365,477],axis=2)
  cells={n:split(a) for n,a in data.items()}
  for n,v in cells.items():
   agg=np.stack([a.mean((0,2)) for a in v])
   for j,step in enumerate(steps):
    u=agg[:,j].mean(0)
    rows.append(dict(panel=panel,model=n,step=step,ppl=np.exp(u[1]),**dict(zip(metrics,u))))
    for s,x in zip(groups,agg[:,j]):detail.append(dict(group=s,model=n,step=step,**dict(zip(metrics,x))))
  keys=[(x,y,k) for x,y in contrasts for k in (1,3)]
  draws=np.zeros((180000,len(keys)));means=[]
  for i,(sw,w) in enumerate(weights(panel,49139+index)):
   v=np.stack([cells[x][i][:,-1,:,k]-cells[y][i][:,-1,:,k] for x,y,k in keys])
   means.append(v.mean(2))
   if index:
    m,p,den=w
    v=np.stack([np.bincount(p,row,minlength=104) for row in v.reshape(-1,len(p))]).reshape(len(keys),9,104)
   for start in range(0,len(sw),3000):
    sl=slice(start,start+3000)
    b=m[sl]/den[sl,None] if index else w[sl]
    draws[sl]+=np.einsum('ns,ksb,nb->nk',sw[sl],v,b,optimize=True)/(9*len(groups))
  for j,(x,y,k) in enumerate(keys):
   seed=np.mean(means,0)[j];group=np.stack(means)[:,j].mean(1)
   lo,hi=np.quantile(draws[:,j],[.025/28,1-.025/28])
   win=hi<0 and sum(seed<0)>=8 and (not index or max(group)<0)
   loss=lo>0 and sum(seed>0)>=8 and (not index or min(group)>0)
   tests.append(dict(panel=panel,first=x,second=y,metric=metrics[k],estimate=seed.mean(),lo=lo,hi=hi,wins=sum(seed<0),decision='win' if win else 'loss' if loss else 'unresolved'))
   print(panel,x,y,metrics[k],*[round(q*1000,3) for q in (seed.mean(),lo,hi)],tests[-1]['decision'])
 save('tests',tests);save('trajectory',rows);save('by_source',detail)
if __name__=='__main__':main()
