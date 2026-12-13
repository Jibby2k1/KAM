from pathlib import Path
import csv, numpy as np
root=Path('receipts')
steps=[0,32,128,512,1024,1536,2048]
names=['dot-L','dot-C','radial-L','radial-C']
metrics='raw cal acc logrank mrr topchange rankchange slack offset'.split()
sources='wire reviews xsum arxiv c4'.split()
def save(name,rows):
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(i,seed):
 model,arm=names[i].split('-')
 name=f'{model}-{seed}-{arm}.npz'
 with np.load(root/name) as d,np.load(Path('../xpiecefrequency-v1/receipts')/name) as ref:
  for k in ['init','head','trace','rows']:np.testing.assert_array_equal(d[k],ref[k])
  for j in (0,1024,2048):
   for h in range(5):
    for field,col in [('eval',0),('cal',1)]:
     v=ref[f'{field}{j}_{h}'][:8]/4800
     np.testing.assert_allclose(d[f'score{j}'][h,:,col],v[:,0],atol=3e-6,rtol=0)
     np.testing.assert_allclose(d[f'score{j}'][h,:,2],v[:,1],atol=1/4800+1e-10,rtol=0)
   assert d[f'dev{j}'][0]==ref[f'scale{j}']
  return np.stack([d[f'score{j}'] for j in steps]),np.array([d[f'dev{j}'][0] for j in steps])
def main():
 data=[[get(i,s) for s in range(46101,46110)] for i in range(4)]
 a,beta=[np.array([[d[k] for d in row] for row in data]) for k in range(2)]
 assert a.shape==(4,9,7,5,8,9) and np.isfinite(a).all()
 np.testing.assert_allclose(a[...,0],a[...,3]+a[...,7]+a[...,8],atol=1e-12,rtol=0)
 assert a[...,7].min()>=0 and np.all(a[:,:,0,:,:,5:7]==0)
 for i in [0,2]:np.testing.assert_array_equal(a[i,:,0],a[i+1,:,0])
 print('36 training tapes, 252 state fingerprints, 108 prior endpoint evaluations verified')
 rows=[];panels=[]
 for i,n in enumerate(names):
  for j,step in enumerate(steps):
   z=a[i,:,j]
   rows.append(dict(model=n,step=step,beta=beta[i,:,j].mean(),boundary=sum(np.isin(beta[i,:,j],[.5,2.])),**dict(zip(metrics,z.mean((0,1,2))))))
   for h,s in enumerate(sources):panels.append(dict(model=n,step=step,source=s,**dict(zip(metrics,z[:,h].mean((0,1))))))
 save('trajectory',rows);save('sources',panels)
 rng=np.random.default_rng(49129);N=180000
 sw=rng.multinomial(9,[1/9]*9,N)
 bw=np.stack([rng.multinomial(8,[1/8]*8,N) for _ in sources],1)
 tests=[]
 for x,y in [(1,0),(3,2),(2,0),(3,1)]:
  for j in [4,6]:
   for col in [1,3]:
    diff=a[x,:,j,:,:,col]-a[y,:,j,:,:,col]
    vals=np.einsum('ns,stb,ntb->n',sw,diff,bw,optimize=True)/360
    for k in [0,321,N-1]:
     si=np.repeat(np.arange(9),sw[k])
     np.testing.assert_allclose(vals[k],np.mean([diff[si][:,t,np.repeat(np.arange(8),bw[k,t])].mean() for t in range(5)]),atol=1e-12)
    lo,hi=np.quantile(vals,[.025/16,1-.025/16])
    wins=sum(diff.mean((1,2))<0)
    tests.append(dict(first=names[x],second=names[y],step=steps[j],metric=metrics[col],estimate=diff.mean(),lo=lo,hi=hi,wins=wins,passes=hi<0 and wins>=8))
 save('tests',tests)
 for r in tests:print(r['first'],r['second'],r['step'],r['metric'],*[round(r[k]*1000,3) for k in ['estimate','lo','hi']],r['wins'])
if __name__=='__main__':main()
