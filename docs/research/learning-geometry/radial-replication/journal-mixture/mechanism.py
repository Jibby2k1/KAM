"""Descriptive pressure on the signed-training advantage. Inputs stay private."""
import csv
from pathlib import Path
import numpy as np

def parts(logs):
 c,s,b=logs
 a=s-b
 z=c-(s+b)/2
 h=np.logaddexp(s,c)-np.logaddexp(b,c)
 r=h-a/2
 def gap(x):
  d=(x-c)/2
  return np.logaddexp(d,-d)-np.log(2.)
 np.testing.assert_allclose(r,gap(s)-gap(b),rtol=0,atol=1e-12)
 assert np.all(np.abs(h)<=np.abs(a)+1e-12)
 assert np.all(h*np.sign(a)>=-1e-12)
 assert np.all(r*np.sign(a)*np.sign(z)<=1e-12)
 assert np.max(np.abs(r[(a==0)|(z==0)]),initial=0)<1e-12
 return a,z,h,r

def table(x,arch):
 a,z,h,r=parts(x)
 out=[]
 for i,j in [(1,1),(-1,1),(1,-1),(-1,-1),(0,0)]:
  sel=((a==0)|(z==0)) if not i else ((a*i>0)&(z*j>0))
  aa=np.abs(a[sel]).sum()
  out.append(dict(arch=arch,neural_sign=i,count_side=j,share=sel.mean(),
    neural=a[sel].sum()/a.size,mixed=h[sel].sum()/a.size,residual=r[sel].sum()/a.size,
    retained=np.abs(h[sel]).sum()/aa if aa>0 else None))
 for k,v in [('share',1),('neural',a.mean()),('mixed',h.mean()),('residual',r.mean())]:
  np.testing.assert_allclose(sum(row[k] for row in out),v,rtol=0,atol=1e-12)
 return out

def run():
 out=[]
 for i,name in enumerate(('dot','radial')):
  arr=[]
  for j in range(24):
   with np.load(Path('receipts')/f'mix-{i*24+j}.npz') as d:
    x=d['target_logs']
    assert x.shape==(3,1024,150) and x.dtype==np.float64 and np.isfinite(x).all() and (x<=0).all()
    np.testing.assert_allclose(-x.mean(-1),d['score'][:3,:,0],rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.log(2)-np.logaddexp(x[:1],x[1:]).mean(-1),d['score'][3:,:,0],rtol=0,atol=1e-10)
    arr.append(x)
  t=table(np.stack(arr,axis=1),name)
  tests=list(csv.DictReader(open('tests.csv')))
  for k in ('neural','mixed'):
   ref,=[float(r['estimate']) for r in tests if r['contrast']==name+'-'+k and r['metric']=='cal']
   np.testing.assert_allclose(sum(row[k] for row in t),ref,rtol=0,atol=1e-10)
  out.extend(t)
 with open('attribution.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)

if __name__=='__main__':
 import sys
 if sys.argv[1:]==['--self-test']:
  t=table(np.array([[-1,-1,-4,-4,-2,-1],[-2,-3,-2,-3,-1,-1],[-3,-2,-3,-2,-3,-1]],float),'test')
  assert all(np.isclose(r['share'],1/6) for r in t[:4])
  assert t[0]['retained']<.5<t[2]['retained']
  assert np.isclose(t[-1]['retained'],.5)
  table(-np.random.default_rng(51103).exponential(5,size=(3,100000)),'test')
  print('Passed ties, threshold, four sign cells, 100,000 random log identities and total reconstruction.')
 elif len(sys.argv)==1:run()
 else:raise SystemExit(2)
