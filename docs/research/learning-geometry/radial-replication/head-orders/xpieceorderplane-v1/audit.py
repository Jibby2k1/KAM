"""Reproduce order-plane summaries and effect links from published head tables."""
from pathlib import Path
import csv,numpy as np,itertools as it
def read(p):return list(csv.DictReader(open(p)))
def arrays(path):
 d=np.full((2,6,4,7,2,3,3),np.nan)
 for r in read(path):
  k=(['dot','radial'].index(r['arch']),int(r['seed'])-50111,int(r['order']),[0,32,128,512,1024,1536,2048].index(int(r['step'])),int(r['layer'])-1,int(r['head']))
  assert np.isnan(d[k]).all()
  d[k]=[1-float(r['mass']),float(r['cal']),float(r['logrank'])]
 assert np.isfinite(d).all()
 return d
data=[arrays('../xpieceheadtime-v1/heads.csv'),arrays('../xpieceheadtransfer-v1/timing_heads.csv')]
assert np.array_equal(data[0][...,0],data[1][...,0])
def key(r):
 return ['dot','radial'].index(r['scorer']),[0,32,128,512,1024,1536,2048].index(int(r.get('step',r.get('update')))),int(r['layer'])-1
def project(x):
 return np.stack([x[...,i]-x[...,j] for i,j in it.combinations(range(3),2)],-1)/np.sqrt(3)
def pairs(x):return np.stack([x[:,i]-x[:,j] for i,j in it.combinations(range(4),2)],1)
def verify(a,b):np.testing.assert_allclose(a,float(b),atol=1e-12,rtol=1e-11)
def cosine(a,b):return np.vdot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)
s=read('summary.csv');links=read('link.csv')
assert len(s)==196 and len(links)==784
for r in s:
 a,t,l=key(r)
 x=data[0][a,:,:,:,l,:,0]
 if r['start']!='all':x=x[[int(r['start'])-50111]]
 verify(x[:,:,t].mean(),r['remote_mean'])
 y=project(x)
 v,w=pairs(y[:,:,t]),pairs(y[:,:,-1])
 verify(1-np.sum(v*v)/(4*np.sum(y[:,:,t]**2)),r['shared_fraction'])
 verify(np.vdot(v,w)/np.vdot(w,w),r['progress'])
 if t:verify(cosine(v,w),r['cosine'])
for r in links:
 a,t,l=key(r)
 d=data[['PNNL','CORDIS'].index(r['source'])][a,:,:,:,l]
 if r['seed']!='all':d=d[[int(r['seed'])-50111]]
 v,w=project(d[:,:,t,:,0]),project(d[:,:,-1,:,1+int(r['metric']=='logrank')])
 verify(cosine(v,w),r['raw'])
 if t:verify(cosine(pairs(v),pairs(w)),r['conditional'])
print('Verified 196 geometry and 784 sensitivity rows by pairwise differences across heads and training orders. Both panels had identical probe masses.')
