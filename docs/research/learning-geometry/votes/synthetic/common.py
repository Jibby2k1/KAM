"""Shared generator, storage and arm conventions. All arrays use float64."""
import os,sys,csv,time,hashlib
from pathlib import Path
import numpy as np
assert __debug__
os.umask(0o077)
worlds='pair mixed direct null'.split()
arms='S U F N P0 R0 R1 R2 J0 J1 J2'.split()
refs='L ALL LOCK ONE ORACLE'.split()
names=arms+refs
labels='S U F N P0 R J L ALL LOCK ONE ORACLE'.split()
steps=[0,1,8,32,96]
blocks=range(32)
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def verify(f):
 for line in Path(f).read_text().splitlines():
  h,n=line.split(maxsplit=1)
  assert digest(n)==h,n
def seal(f,files):
 with open(f,'x') as out:
  for name in files:print(digest(name),name,sep='  ',file=out)
 verify(f)
def save(name,**kw):
 with open(name,'xb') as out:np.savez_compressed(out,**kw)
def write(name,rows):
 with open(name,'x',newline='') as out:
  w=csv.DictWriter(out,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
def sig(g):return .5+.5*np.tanh(g*.5)
def signs(rng,shape):return 2.*rng.integers(2,size=shape)-1.
def rule(b):
 rng=np.random.default_rng(800000+10*b)
 v=np.zeros((2,6))
 for i in [0,1]:v[i,rng.choice(6,3,replace=False)]=signs(rng,3)/np.sqrt(3)
 return v
def panel(b,i,r=.875):
 assert (b in blocks or b==300) and i in [1,2,3]
 if b!=300 and i>=2:assert Path('TRAINED.sha').is_file()
 if b!=300 and i==3:assert Path('FROZEN.sha').is_file()
 assert r==.875 or (i==3 and r==.125)
 a,k=rule(b)
 rng=np.random.default_rng(800000+10*b+i)
 n=[0,48,32,128][i]*16
 x,z=signs(rng,(n,6)),signs(rng,(n,6))
 d=np.repeat(signs(rng,n//16)*(np.arange(n//16)%8==0),16)
 u=(x@a)*(z@k)
 c=np.sign(u)*np.where(rng.random(n)<r,1.,-1.)
 L=np.column_stack((np.ones(n),x,z,c,d))
 P=(x[:,:,None]*z[:,None,:]).reshape(n,36)
 logit=np.array([1.65*u,1.65*u+2*d,2*d,np.zeros(n)])
 p=sig(logit)
 y=(rng.random(n)<p).astype(float)
 return L,P,y,p,u
def randoms(b,t):
 rng=np.random.default_rng(801000+3*b+t)
 r=rng.standard_normal((2,6))
 order=np.concatenate([rng.permutation(16)+16*i for i in range(3)])
 return r/np.linalg.norm(r,axis=1,keepdims=True),order
def branches(theta,L):
 return theta[...,:15]@L.T,theta[...,15:21]@L[:,1:7].T,theta[...,21:27]@L[:,7:13].T
def raw(theta,L):
 linear,q,k=branches(theta,L)
 return linear+q*k
def reference(L,P,u,axis,ref):
 base=ref[...,:15]@L.T
 prod=(axis[:,0]@L[:,1:7].T)*(axis[:,1]@L[:,7:13].T)
 base[:,1]+=ref[:,1,15:]@P.T
 base[:,2]+=ref[:,2,15:16]*prod
 base[:,3]+=ref[:,3,15:16]*P[:,0]
 base[:,4]+=ref[:,4,15:16]*u
 return base
def joint(theta,L,P,u,axis,ref):
 score=raw(theta,L)
 z=reference(L,P,u,axis,ref)
 return np.concatenate([score,np.broadcast_to(z,(len(steps),*z.shape))],2)
