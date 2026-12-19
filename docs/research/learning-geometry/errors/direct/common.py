import csv,itertools,os,hashlib,sys
from pathlib import Path
import numpy as np
assert __debug__
os.umask(0o077)
worlds=['plus','minus','null','corrupt']
arms='DO SO BO FO SM SL SJ SC SP SR'.split()
allnames=arms+['product','lookup','ridge']
steps=[0,1,16,32,96]
blocks=range(16)
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def verify(f):
 for line in Path(f).read_text().splitlines():
  h,p=line.split(maxsplit=1)
  assert digest(p)==h,p
def seal(f,items):
 with open(f,'x') as out:
  for p in items:print(digest(p),p,sep='  ',file=out)
 verify(f)
def write(f,rows):
 with open(f,'x',newline='') as out:
  w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def save(f,**kw):
 with open(f,'xb') as out:np.savez_compressed(out,**kw)
def panel(j,i,r=.875):
 assert i in [0,1,2]
 if i>=1:assert Path('TRAINED.sha').exists()
 if i==2:assert Path('FROZEN.sha').exists()
 h=[48,32,128][i]
 rng=np.random.default_rng(730000+10*j+i)
 sign=lambda *s:2*rng.integers(2,size=s)-1
 T=sign(h)
 B=sign(h,8);N=sign(h,8,5)
 L=rng.random((h,8));V=rng.random((h,8,2));W=rng.random((h,8,2));J=sign(h,8)
 A=np.tile([1,-1],8*h)
 B=np.repeat(B,2);N=np.repeat(N.reshape(-1,5),2,0)
 U=A*B;C=U*np.repeat(np.where(L<r,1,-1),2)
 x=np.column_stack((A,B,C,N)).astype(float)
 p=.5+np.array([.3,-.3,0.,.3])[:,None]*U
 y=(V.ravel()<p).astype(float)
 if i==0:y[3]=np.where(W.ravel()<np.where(y[3],.35,.05),1-y[3],y[3])
 orientation=np.repeat(T,16)
 return x,y,p,np.repeat(J,2),orientation
def features(x):
 a,b=np.triu_indices(8,k=1)
 return np.column_stack((np.ones(len(x))*2,x[:,a]*x[:,b]))/np.sqrt(32.)
def init(j):
 theta=[]
 for t in range(3):
  rng=np.random.default_rng(731000+3*j+t)
  theta.append(np.r_[rng.standard_normal((9,8)).ravel()/3,rng.standard_normal(8)*.15,np.zeros(8)])
 return np.broadcast_to(np.array(theta)[None,:,None],(4,3,10,88)).copy()
def prob(z):return 1/(1+np.exp(-z))
def score(par,x):
 w=par[...,:72].reshape(*par.shape[:-1],9,8)
 z=np.column_stack([x,np.ones(len(x))])@w
 f=np.abs(z);f[...,0,:,:]=z[...,0,:,:];f[...,2,:,:]=z[...,2,:,:]*np.roll(z[...,2,:,:],-1,-1)
 return (par[...,None,72:80]*z+np.tanh(par[...,None,80:])*f).sum(-1)/np.sqrt(8.)
def refs(fit,x):
 a,y=fit[:2]
 def ids(x):
  return ((x[:,0]*x[:,1]>0).astype(int),((x>0).astype(int)@(2**np.arange(8))))
 data=[]
 for ii,jj in zip(ids(a),ids(x)):
  denom=2+np.bincount(ii,minlength=256)
  pp=np.stack([(1+np.bincount(ii,weights=q,minlength=256))/denom for q in y])[:,jj]
  data.append(pp)
 f=features(a);w=np.linalg.solve(f.T@f/len(a)+.01*np.eye(29),f.T@(y.T-.5)/len(a))
 data.append(np.clip(.5+(features(x)@w).T,.01,.99))
 p=np.stack(data,1)
 return np.log(p/(1-p))
def forecast(par,fit,x):
 z=score(par,x);q=refs(fit,x)
 return np.concatenate([z,np.broadcast_to(q[None,:,None,:,:],(*z.shape[:3],3,len(x)))],3)
