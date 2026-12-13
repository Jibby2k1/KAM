from residual import install
from train import make
from context import restrict
from calibration import forward
from masks import masks
import torch as t
from copy import deepcopy
t.set_num_threads(1)
t.manual_seed(49531)
x=t.randint(2046,(4,151))
flags=t.randint(2,(2046,2)).bool()
probe=t.nn.Linear(192,1)
def logits(m,x):
 return forward(m,probe,x,masks(x[:,:-1],flags))[1]
def loss(m):
 return t.nn.functional.cross_entropy(logits(m,x).flatten(0,1),x[:,1:].flatten())
for arch in ['dot','radial']:
 base=make(192,arch,49530,'cpu').double()
 base.flag=t.nn.Parameter(t.randn(192,dtype=t.double))
 probe.double()
 ref=deepcopy(base)
 restrict(ref)
 loss(ref).backward()
 for arm in ['full','self']:
  m=deepcopy(base)
  install(m,arm)
  assert t.equal(logits(m,x),logits(ref,x))
  loss(m).backward()
  for n,p in ref.named_parameters():
   assert t.equal(p.grad,m.get_parameter(n).grad),n
  gs=t.cat([block.scale.grad for block in m.body[:2]])
  assert t.isfinite(gs).all() and (gs.abs()>1e-10).all()
  eps=1e-5
  errs=[]
  with t.no_grad():
   for i in range(6):
    s=m.body[i//3].scale
    s[i%3]=eps
    plus=loss(m)
    s[i%3]=-eps
    minus=loss(m)
    s.zero_()
    errs.append(float(abs(gs[i]-(plus-minus)/(2*eps))))
   assert max(errs)<1e-8
   for block in m.body[:2]:block.scale.fill_(0.4)
   y=x.clone();y[:,:100]=(x[:,:100]+3)%2046
   a=logits(m,x)
   diff=float((a[:,108:]-logits(m,y)[:,108:]).abs().max())
   assert (diff>0)==(arm=='full')
   y=x.clone();y[:,100:]=(x[:,100:]+3)%2046
   assert t.equal(a[:,:100],logits(m,y)[:,:100])
   print(arch,arm,'exact local logits and original gradients; scale gradient min',gs.abs().min().item(),'max finite difference error',max(errs),'prefix effect',diff)
