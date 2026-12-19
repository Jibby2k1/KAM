"""Low-rank assignment on two simultaneous requests. No generator is called on import."""
import csv,math,hashlib,os
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
assert __debug__
os.umask(0o077)
seeds=tuple(range(7311,7317))
regimes={'skew':.875,'even':.5}
modes='DPSQX'
rules='OKGJ'
arms=tuple(k+r for k in modes for r in rules)
steps=(0,1,4,16,32,64,128)
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def check(name):
 path=Path(name)
 for row in path.read_text().splitlines():
  h,n=row.split(maxsplit=1)
  assert sha(path.parent/n)==h,n
def seal(name,files):
 with open(name,'x') as out:
  for f in files:print(sha(f),os.path.relpath(f,Path(name).parent),sep='  ',file=out)
 check(name)
def table(name,rows):
 with open(name,'x',newline='') as out:
  wr=csv.DictWriter(out,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def base_data(seed,H,r):
 rng=np.random.default_rng(seed)
 def signs(*sizes):return 2*rng.integers(0,2,size=sizes)-1
 orient=signs(H,1);A=signs(H,16);B=signs(H,16);N=signs(H,16,5)
 L=rng.random((H,16));V=rng.random((H,16,2));J=signs(H,16)
 T=np.broadcast_to(orient,A.shape)
 U=A*B
 S=U*np.where(L<r,1,-1)
 x=np.concatenate([A[...,None],B[...,None],S[...,None],N,np.ones_like(A)[...,None]],axis=-1)
 x=np.stack([x,x*np.array([1,-1,-1,-1,-1,-1,-1,-1,1])],axis=-2)
 y=(T*U)[...,None]*np.array([1,-1])*np.where(V<.8,1,-1)
 return tuple(t.tensor(z.reshape(H*16,*z.shape[2:]),dtype=t.float64) for z in [x,U,T,y,J])
def init(seed):
 r=np.random.default_rng(seed)
 theta=np.r_[r.standard_normal((9,8)).ravel()/3,r.standard_normal(8)*.15,np.zeros(8)]
 return t.tensor(np.tile(theta,(20,1)),dtype=t.float64)
def project(g,amplitude,info=False):
 raw=t.stack([g/2,-g/2],dim=-1)
 w=t.softmax(raw,dim=-1)
 h=raw-(raw*w).sum(-1,keepdim=True)
 var=(w*h.square()).sum(-1,keepdim=True)
 ratio=(w*h.relu().square()).sum(-1,keepdim=True)/var.clamp_min(1e-20)
 coeff=t.where(var>1e-20,ratio,0.)
 z=raw+amplitude[...,None]*(h.relu()-coeff*h)
 adjusted=z[...,0]-z[...,1]
 if info:return adjusted,var.squeeze(-1)
 return adjusted
def margin(theta,x,monitor=None):
 n=x.shape[0]
 W=theta[:,:72].reshape(-1,9,8)
 a,b=theta[:,None,72:80],theta[:,None,80:].tanh()
 z=x.reshape(-1,9)@W
 extra=t.cat((z[:8],z[8:12].abs(),z[12:16].square(),(x[:,:,0]*x[:,:,1]).reshape(1,-1,1).expand(4,-1,8)),0)
 raw=(a*z+b*extra).sum(-1)/math.sqrt(8)
 hp,v=project(raw[4:8],theta[4:8,80:].mean(-1,keepdim=True).tanh(),True)
 if monitor is not None:
  with t.no_grad():monitor.append(t.stack([(v<=1e-20).sum(),(hp-raw[4:8]).abs().max(),v.min(),raw[4:8].abs().max()]))
 g=t.cat((raw[:4],hp,raw[8:]),0).reshape(20,n,2)
 return g[:,:,0]-g[:,:,1]
def objective(theta,x,U,T,y,J,monitor=None):
 d=margin(theta,x,monitor)
 route=t.sigmoid(d)
 adj=2*route-1
 hit=(y[:,0]-y[:,1])*.5*T
 # Expected fraction of training rows whose observed sign asks for the first address of the uncrossed assignment.
 target=.5*(1+hit)
 rare=.2+.6*route
 nll=-(target*rare.log()+(1-target)*t.log1p(-rare))
 # Average the four Gaussian entries under the two-by-two coupling for each request pair.
 c=math.exp(-2)
 a=(1+c)/2
 k=(1-c)/2*hit*adj
 aux=t.stack([t.zeros_like(d),-(a+k).log(),F.softplus(-U*d),-(a+J*k).log()],-1)
 selector=t.eye(4,dtype=d.dtype,device=d.device).repeat(5,1)
 return nll.mean(1)+.25*(aux.mean(1)*selector).sum(-1)
