import csv, numpy as np
from pathlib import Path
sources=['denver','king','alameda']
models=['dot-L','dot-C','radial-L','radial-C']
steps=[0,32,128,512,1024,1536,2048]
metrics='raw cal acc logrank mrr topchange rankchange slack offset'.split()
def write(name,rows):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(model,seed):
 arch,arm=model.split('-')
 name=f'{arch}-{seed}-{arm}.npz'
 with np.load('receipts/'+name) as d,np.load('../receipts/'+name) as r:
  for k in ('init','head','trace','rows',*[f'dev{j}' for j in steps]):np.testing.assert_array_equal(d[k],r[k])
  return np.stack([d[f'score{j}'] for j in steps])
def main():
 assert '252 state fingerprints' in Path('../audit.log').read_text() and len(Path('../tests.csv').read_text().splitlines())==17
 data=np.array([[load(m,s) for s in range(46101,46110)] for m in models])
 assert data.shape==(4,9,7,616,9) and np.isfinite(data).all()
 assert data[...,7].min()>=0 and np.all(data[:,:,0,:,5:7]==0)
 np.testing.assert_allclose(data[...,0],data[...,3]+data[...,7]+data[...,8],atol=1e-12,rtol=0)
 for i in (0,2):np.testing.assert_array_equal(data[i,:,0],data[i+1,:,0])
 months=[np.load(k+'-month.npy') for k in sources]
 calendar=np.unique(np.concatenate(months))
 assert len(calendar)==104
 pos=[np.searchsorted(calendar,v) for v in months]
 slices=np.split(data,np.cumsum(list(map(len,pos)))[:-1],axis=3)
 means=np.array([a.mean(3) for a in slices])
 rows=[]
 for name,a in zip(sources+['equal'],[*means,means.mean(0)]):
  for i,m in enumerate(models):
   for j,step in enumerate(steps):
    v=a[i,:,j].mean(0)
    rows.append(dict(source=name,model=m,step=step,ppl=np.exp(v[1]),**dict(zip(metrics,v))))
 write('trajectory',rows)
 N=180000
 rng=np.random.default_rng(49131)
 sw=rng.multinomial(9,[1/9]*9,N)
 bw=rng.multinomial(104,[1/104]*104,N).astype(np.int16)
 counts=np.array([np.bincount(p,minlength=104) for p in pos])
 while True:
  den=bw@counts.T
  bad=(den==0).any(1)
  if not bad.any():break
  bw[bad]=rng.multinomial(104,[1/104]*104,bad.sum())
 tests=[]
 for x,y in [(1,0),(3,2),(2,0),(3,1)]:
  for col in [1,3]:
   diffs=[s[x,:,-1,:,col]-s[y,:,-1,:,col] for s in slices]
   vals=np.zeros(N)
   for i,(p,d) in enumerate(zip(pos,diffs)):
    total=np.stack([np.bincount(p,weights=row,minlength=104) for row in d])
    for start in range(0,N,5000):
     u=slice(start,start+5000)
     vals[u]+=((sw[u]@total)*bw[u]).sum(1)/den[u,i]/27
   for k in (0,719,N-1):
    si=np.repeat(np.arange(9),sw[k])
    check=np.mean([np.repeat(d[si],bw[k,p],axis=1).mean() for p,d in zip(pos,diffs)])
    np.testing.assert_allclose(vals[k],check,atol=1e-12)
   lo,hi=np.quantile(vals,[.025/8,1-.025/8])
   seed=np.mean([d.mean(1) for d in diffs],0);local=np.array([d.mean() for d in diffs])
   years=[np.mean([d[:,m//100!=yr].mean() for m,d in zip(months,diffs)]) for yr in np.unique(calendar//100)]
   outcome='win' if hi<0 and sum(seed<0)>=8 and max(local)<0 else 'loss' if lo>0 and sum(seed>0)>=8 and min(local)>0 else 'unresolved'
   tests.append(dict(first=models[x],second=models[y],metric=metrics[col],estimate=seed.mean(),lo=lo,hi=hi,wins=sum(seed<0),decision=outcome,min_year_drop=min(years),max_year_drop=max(years),**dict(zip(sources,local))))
 write('tests',tests)
 print('Verified training, calibration, decomposition and paired resampling for 36 fits, 616 meetings and 104 calendar months.')
if __name__=='__main__':main()
