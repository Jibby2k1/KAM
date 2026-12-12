import json,numpy as np,torch as t
from pathlib import Path
t.manual_seed(417)
t.set_num_threads(1)
for i in range(50):
 h=t.arange(60)%11
 H=t.nn.functional.one_hot(h,11).double()
 p=t.randn(60,dtype=t.double).softmax(0)
 a,b=t.rand(2,dtype=t.double)
 r=t.rand(11,dtype=t.double);r[i%11]=0;r/=r.sum()
 m=(a*(p@H)+b*r)/(a+b)
 q=p*m[h]/(p@H)[h]
 def loss(z):
  probability=z.softmax(0)
  return -a*p@z.log_softmax(0)-b*r@(probability@H).log()
 z=q.log().requires_grad_()
 assert t.autograd.grad(loss(z),z)[0].abs().max()<1e-12
 assert loss(z)<=loss(z+t.randn_like(z))
print('50 stationary gradients and perturbations passed')
