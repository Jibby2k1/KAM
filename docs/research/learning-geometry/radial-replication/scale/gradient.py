import torch as t
import math
t.set_num_threads(1)
t.manual_seed(2657)
for n in (32,64,128):
 q,k,v=[t.randn(2,3,17,n,dtype=t.double,requires_grad=True) for _ in range(3)]
 target=t.randn_like(q)
 mask=t.ones(17,17,dtype=t.bool).triu(1)
 def gradients(stop):
  cost=.5*k.square().sum(-1)
  z=(q@k.transpose(-1,-2)-(cost.detach() if stop else cost).unsqueeze(-2))/math.sqrt(n)
  a=z.masked_fill(mask,-t.inf).softmax(-1)
  y=a@v
  return y.detach(),t.autograd.grad((y*target).mean(),(q,k,v,z))
 u,(dq,dk,dv,dz)=gradients(False)
 w,(eq,ek,ev,ez)=gradients(True)
 assert all(t.equal(a,b) for a,b in [(u,w),(dq,eq),(dv,ev),(dz,ez)])
 change=-k*dz.sum(-2).unsqueeze(-1)/math.sqrt(n)
 t.testing.assert_close(dk-ek,change,atol=1e-14,rtol=1e-12)
 print(n,'max error',float((dk-ek-change).detach().abs().max()),'relative key gradient change',float((change.norm()/dk.norm()).detach()))
