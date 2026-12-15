import math
import torch as t
def displacement(h,q):
 c=h.curve
 v=c[...,:4].reshape(3,16,2,2)
 w=c[...,6:].reshape(3,16,2,2)
 l=t.einsum('bhspi,hpji->bhspj',q.reshape(*q.shape[:-1],16,2),v)
 gap=(l+c[None,:,None,:,4:6]).abs()-l.abs()
 return t.einsum('bhspj,hpij->bhspi',gap,w).flatten(-2)
def correction(h,q,k,key):
 # Value to subtract from native scores. No fit to the evaluation batch.
 if key=='off':d=displacement(h,q)
 elif key.startswith('shared'):d=displacement(h,q)-h.means[int(key[-1])][None,:,None,:]
 elif key.startswith('remainder'):d=h.means[int(key[-1])][None,:,None,:]
 else:raise ValueError(key)
 return (d@k.transpose(-1,-2))/math.sqrt(q.size(-1))
def cycles(delta):
 a=delta-delta[...,:,:1]
 x=a-a[...,-1:,:]
 L=delta.shape[-1]
 return x[...,1:-1,1:-1].tril().square().sum((-1,-2))*2/((L-2)*(L-1))
def projection(native,base):
 # Diagnostic only. No fitted preferences or logits leave this function.
 n=native.shape[-1]
 mask=t.ones(n,n,dtype=t.bool,device=native.device).triu(1)
 def dist(z):return z.double().masked_fill(mask,-t.inf).softmax(-1)
 p,r=dist(native),dist(base)
 mass=p.sum(-2,keepdim=True)
 z=r
 for step in range(512):
  z=z*(mass/z.sum(-2,keepdim=True))
  z=z/z.sum(-1,keepdim=True)
  if step%8==7 and float((z.sum(-2,keepdim=True)-mass).abs().max())<1e-10:break
 def log(x):return x.masked_fill(mask,1).log()
 def kl(x,y):return (x*(log(x)-log(y))).sum(-1).mean(-1)
 total,resid,shared=kl(p,r),kl(p,z),kl(z,r)
 err=(total-resid-shared).abs()
 col=(z.sum(-2)-mass.squeeze(-2)).abs().amax(-1)
 row=(z.sum(-1)-1).abs().amax(-1)
 gap=cycles(native.double()-base.double())
 assert float(col.max())<1e-10 and float(err.max())<1e-11
 assert float(cycles(log(z)-log(r)).max())<1e-18
 return t.stack([total,resid,shared,gap,err,col,row],-1)
