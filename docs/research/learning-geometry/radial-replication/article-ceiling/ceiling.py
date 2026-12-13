import numpy as np
from mixture import grid,evaluate
def optimize(r):
 # Each row is one independently optimized group.
 assert r.ndim==2 and np.isfinite(r).all() and r.min()>-1
 lo=np.zeros((len(r),1));hi=lo+1
 def grad(b):return (r/(1+b*r)).mean(1,keepdims=True)
 for _ in range(36):
  mid=(hi+lo)/2
  up=grad(mid)>0
  lo=np.where(up,mid,lo);hi=np.where(up,hi,mid)
 b=np.where(lo==0,0,np.where(hi==1,1,(hi+lo)/2))
 g=grad(b)
 val=np.log1p(b*r).mean(1,keepdims=True)
 upper=val+np.maximum(-b*g,(1-b)*g)
 assert (upper-val).max()<1e-9 and val.min()>-1e-11
 return np.hstack([b,val,upper,g])
def measures(c,n):
 num=len(c)
 w=evaluate(c.reshape(-1,150),n.reshape(-1,150))[2].reshape(num,64,150)
 ref=w[:,:32];pool=ref.mean(1,keepdims=True);own=w[:,32:]
 u,v=c[:,:32],n[:,:32]
 ll=np.log((1-grid)*u[...,None]+grid*v[...,None]).reshape(num,32,3,50,11).sum((1,3))
 const=grid[ll.sum(1).argmax(1)][:,None,None]
 phase=grid[ll.argmax(2)].repeat(50,axis=1)[:,None,:]
 x,y=c[:,32:],n[:,32:]
 def prob(a):return (1-a)*x+a*y
 out=[];globalfits=[]
 for base in [const,phase]:
  p=prob(base)
  for center in (False,True):
   raw=base+(own-pool) if center else own
   end=raw.clip(0,1)
   sham=(base+(ref-pool)).clip(0,1) if center else ref
   r=prob(end)/p-1
   ctrl=prob(sham)/p-1
   full=np.log1p(r);q=np.log1p(.25*r)
   fixed=-np.log(p)
   fields=[fixed,r,-full,q,q-np.log1p(.25*ctrl),raw!=end,np.abs(end-base),-np.log(prob(.75*base+.25*end))]
   episode=optimize(r.reshape(num,-1))
   shared=optimize(r.reshape(1,-1))[0]
   assert shared[2]<=episode[:,2].mean()+1e-9
   assert np.all(episode[:,2]>=q.mean((1,2))-1e-10)
   out.append(np.column_stack([*[a.mean((1,2)) for a in fields],episode]))
   globalfits.append(shared)
 return np.stack(out),np.stack(globalfits)
