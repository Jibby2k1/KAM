"""Conditional forward KL to a positive-temperature ray, with explicit boundary term."""
import torch as t
def projection(x,y,iterations=44):
 assert x.shape==y.shape and x.dtype==y.dtype==t.float64
 x=x-x.amax(-1,True)
 p=y.log_softmax(-1);r=x.log_softmax(-1)
 def avg(logp):return (logp.exp()*x).sum(-1,True)
 goal=avg(p)
 lo=t.zeros_like(goal);hi=lo+16
 def mu(b):return avg((x*b).log_softmax(-1))
 cold=goal>=mu(hi);hot=goal<=mu(lo)
 flat=(x.amin(-1,True)==0)
 for _ in range(iterations):
  mid=(lo+hi)/2
  small=mu(mid)<goal
  lo=t.where(small,mid,lo);hi=t.where(small,hi,mid)
 b=t.where(flat,1.,t.where(hot,0.,t.where(cold,16.,(lo+hi)/2)))
 q=(b*x).log_softmax(-1)
 def kl(u,v):return (u.exp()*(u-v)).sum(-1,True)
 mismatch=goal-avg(q)
 error=(b-1)*mismatch
 total,remaining,scale=kl(p,r),kl(p,q),kl(q,r)
 t.testing.assert_close(total,remaining+scale+error,atol=1e-10,rtol=1e-10)
 assert error.min()>-1e-8
 return t.cat([b,total,remaining,scale,error,(~flat&(cold|hot)).double()],-1)
if __name__=='__main__':
 t.manual_seed(615);t.set_num_threads(1)
 for k in (1,2,31,2046):
  x=t.randn((64,k),dtype=t.float64)
  z=t.randn_like(x)
  for y in (x,.3*x,2*x,-x,25*x,x+z):
   v=projection(x,y)
   t.testing.assert_close(v,projection(x+2,y-3),atol=1e-8,rtol=1e-8)
   assert v[:,2].max()<1e-9 if y is x else True
   assert (v[:,2]<=v[:,1]+1e-9).all()
  print(k,'random and boundary identities verified')
 x=t.tensor([[2.,1.,-3.]],dtype=t.float64)
 for b in (.3,1.,2.,-1.,25.):
  v=projection(x,x*b)
  assert abs(v[0,0]-min(16,max(0,b)))<1e-4
  if 0<=b<=16:assert v[0,2]<1e-10
 print('temperature recovery verified')
