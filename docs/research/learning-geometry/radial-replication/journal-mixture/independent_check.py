"""Separate arm-mean implementation of the journal bootstrap."""
import csv,sys,json
import numpy as np
from pathlib import Path
def diffs(x):
 out={}
 for j,a in enumerate(['dot','radial']):
  d=x[...,j,:,:3]*[1.,1.,-1.]
  ordinary=d[...,2,:]-d[...,1,:]
  mixed=d[...,4,:]-d[...,3,:]
  pairs={'neural':ordinary,'mixed':mixed,'interaction':mixed-ordinary,'count-ss':d[...,0,:]-d[...,3,:],
         'count-cc':d[...,0,:]-d[...,4,:],'neural-ss':d[...,1,:]-d[...,3,:],'neural-cc':d[...,2,:]-d[...,4,:]}
  for name,z in pairs.items():
   for k,m in enumerate(['cal','logrank','accuracy']):out[a+'-'+name,m]=z[...,k]
  out[a+'-beyond-half','cal']=mixed[...,0]-.5*ordinary[...,0]
 assert len(out)==44
 return out
def draw(x,j,m,n):
 rng=np.random.default_rng(51077)
 s=rng.integers(6,size=(n,6));o=rng.integers(4,size=(n,4));t=rng.integers(3,size=(n,6,3))
 sums=[];num=[]
 for v in range(6):
  u=[(j==v)&(m==k) for k in range(3)]
  sums.append(np.stack([x[mask].sum(0) for mask in u]))
  num.append(np.array([mask.sum() for mask in u]))
 for z in range(0,n,200):
  b=slice(z,z+200)
  y=0
  for v in range(6):
   w=t[b,v]
   y=y+sums[v][w].sum(1)*(num[v].sum()/len(x)/num[v][w].sum(1)).reshape(-1,1,1,1,1,1)
  yield y[np.arange(len(y))[:,None,None],s[b,:,None],o[b,None,:]].mean((1,2))
def test():
 j=np.repeat(np.arange(6),[4,5,6,7,8,9]);m=np.hstack([np.arange(k)%3 for k in [4,5,6,7,8,9]])
 x=np.random.default_rng(415).normal(size=(len(j),6,4,2,5,4))
 r=np.random.default_rng(51077)
 s=r.integers(6,size=(204,6));o=r.integers(4,size=(204,4));t=r.integers(3,size=(204,6,3))
 a=np.concatenate(list(draw(x,j,m,204)))
 for z in [0,199,200,203]:
  b=0
  for v in range(6):
   idx=np.concatenate([np.where((j==v)&(m==k))[0] for k in t[z,v]])
   b+=x[idx][:,s[z,:,None],o[z,None,:]].mean((0,1,2))*(j==v).mean()
  np.testing.assert_allclose(a[z],b,rtol=0,atol=1e-13)
 print('Unbalanced journal resampling matched direct sample repetition.')
def run():
 from replay import verified
 x=np.moveaxis(verified()[0],-2,0)
 j=np.load('intake/fresh-journal.npy');m=np.load('intake/fresh-month.npy')
 names=sorted(json.loads(Path('intake/summary.json').read_text())['journals'])
 vals=diffs(x.mean((0,1,2)))
 samples=diffs(np.concatenate(list(draw(x,j,m,50000))))
 for r in csv.DictReader(open('tests.csv')):
  key=r['contrast'],r['metric']
  a=[vals.pop(key),*np.percentile(samples[key],[2.5/44,100-2.5/44])]
  np.testing.assert_allclose(a,[float(r[k]) for k in ('estimate','lo','hi')],atol=1e-11,rtol=0)
 assert not vals
 y=x.mean((1,2))
 omit={name:diffs(y[j!=k].mean(0)) for k,name in enumerate(names)}
 for r in csv.DictReader(open('leave_journal.csv')):
  key=r['contrast'],r['metric']
  assert abs(omit[r['journal']].pop(key)-float(r['estimate']))<1e-11
 assert not any(omit.values())
 print('All 44 effects, 88 interval endpoints and 264 deletion estimates verified.')
if __name__=='__main__':
 test()
 if len(sys.argv)==1:run()
