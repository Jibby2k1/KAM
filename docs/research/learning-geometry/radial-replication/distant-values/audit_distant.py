"""Independent audit. Bootstrap original arm scores before taking any differences."""
import csv,sys
import numpy as np
def effects(scores):
 # Leading axes are arbitrary. Final four axes are scorer, layer, intervention, metric.
 out={}
 coeff=np.array([[-1,1,0,0,0,0],[-1,0,1,0,0,0],[-1,0,0,1,0,0],[-1,0,0,0,1,0],[-1,0,0,0,0,1],[0,1,-1,0,0,0],[0,1,0,-1,0,0],[0,1,-1,-1,1,0]])
 e=np.einsum('...alkm,tk->...altm',scores,coeff)
 for a,name in enumerate(('dot','radial')):
  for i,label in enumerate(('remote-least','remote-most','recent-least','recent-most','suppress','head-gap','region-gap','specificity')):
   for m,metric in enumerate(('cal','logrank')):
    z=e[...,a,:,i,m]
    for k in [0,1]:out[f'{name}-{k+1}-{label}',metric]=z[...,k]
    if i in (0,4,5,6):out[f'{name}-layer-{label}',metric]=z[...,1]-z[...,0]
 assert len(out)==80
 return out
def sample(x,n):
 r=np.random.default_rng(50977)
 a=r.integers(6,size=(n,6))
 b=r.integers(4,size=(n,4))
 p=x.shape[-2]//2
 y=(x[...,::2,:]+x[...,1::2,:])/2
 flat=np.moveaxis(y,-2,0).reshape(p,-1)
 for i in range(0,n,256):
  j=min(i+256,n)
  d=r.integers(p,size=(j-i,p))
  w=np.array([np.bincount(v,minlength=p) for v in d])/p
  z=(w@flat).reshape(j-i,6,4,2,2,6,2)
  yield z[np.arange(j-i)[:,None,None],a[i:j,:,None],b[i:j,None,:]].mean((1,2))
def test():
 x=np.random.default_rng(4).normal(size=(6,4,2,2,6,16,2))
 y=np.concatenate(list(sample(x,275)))
 r=np.random.default_rng(50977)
 a=r.integers(6,size=(275,6));b=r.integers(4,size=(275,4));p=r.integers(8,size=(275,8))
 for i in (0,25,255,256,274):
  z=x[a[i,:,None],b[i,None,:]]
  v=np.take(z,np.stack((2*p[i],2*p[i]+1),1).flatten(),axis=-2).mean((0,1,-2))
  np.testing.assert_allclose(y[i],v,atol=1e-13)
 e=effects(y)
 np.testing.assert_allclose(e['radial-2-specificity','cal'],(y[:,1,1,1,0]-y[:,1,1,2,0])-(y[:,1,1,3,0]-y[:,1,1,4,0]),atol=1e-14)
 print('Synthetic pair and interaction audit passed.')
def run():
 from replay import verified
 x,dev,held=verified()
 assert x.shape==(6,4,2,2,6,1024,2)
 c=effects(x.mean((0,1,-2)))
 draws=effects(np.concatenate(list(sample(x,50000))))
 mx=0
 for row in csv.DictReader(open('tests.csv')):
  k=row['contrast'],row['metric']
  a=np.array([c.pop(k),*np.percentile(draws[k],[2.5/80,100-2.5/80])])
  b=np.array([float(row[f]) for f in ('estimate','lo','hi')])
  mx=max(mx,np.abs(a-b).max())
  np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)
 assert not c
 print('Independent 80 estimates and 160 bounds agreed. Maximum error',mx)
if __name__=='__main__':
 test()
 if len(sys.argv)==1:run()
