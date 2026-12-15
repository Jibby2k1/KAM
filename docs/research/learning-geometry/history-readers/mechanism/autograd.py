"""Finite numerical check connecting the mixture identity to cross entropy."""
import torch as t
t.manual_seed(82611)
t.set_num_threads(1)
t.set_default_dtype(t.float64)
for n in (3,11,2046):
 z=t.randn(128,n,requires_grad=True)
 mask=t.rand_like(z)>.5
 mask[:,0]=True
 mask[:,1]=False
 h=t.randn(128,1)*3
 y=t.randint(n,(128,))
 def grad(s):
  return t.autograd.grad(t.nn.functional.cross_entropy(s,y,reduction='sum'),z)[0]
 delta=grad(z+h*mask)-grad(z)
 with t.no_grad():
  u=z.masked_fill(~mask,-t.inf).softmax(1)
  v=z.masked_fill(mask,-t.inf).softmax(1)
  def mass(x):return (x.softmax(1)*mask).sum(1,keepdim=True)
  pred=(mass(z+h*mask)-mass(z))*(u-v)
  d=t.randn_like(z)
  d=d-t.where(mask,(u*d).sum(1,True),(v*d).sum(1,True))
  err=(delta-pred).abs().max().item()
  dot=(delta*d).sum(1).abs().max().item()
  assert max(err,dot)<1e-12
  print(n,err,dot)
