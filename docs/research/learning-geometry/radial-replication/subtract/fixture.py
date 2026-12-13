from residual import install,interventions,rotate
from train import make,score
from context import restrict
from calibration import forward
from masks import masks
import torch as t
from copy import deepcopy
t.set_num_threads(1)
t.manual_seed(49805)
x=t.randint(2046,(4,151))
flags=t.randint(2,(2046,2)).bool()
probe=t.nn.Linear(192,1).double()
def logits(m,x):
 return forward(m,probe,x,masks(x[:,:-1],flags))[1]
for arch in ['dot','radial']:
 base=make(192,arch,49806,'cpu').double()
 base.flag=t.nn.Parameter(t.randn(192,dtype=t.double))
 ref=deepcopy(base)
 restrict(ref)
 for arm in ('s','c','b'):
  m=deepcopy(base)
  install(m,arm)
  assert t.equal(logits(m,x),logits(ref,x))
  for b in m.body[:2]:b.scale.data.fill_(-.55)
  z=logits(m,x)
  z.square().mean().backward()
  assert all(t.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
  y=x.clone(); y[:,:100]=(y[:,:100]+1)%2046
  assert t.equal(z[:,108:],logits(m,y)[:,108:])
  h=m.body[0]
  inp=t.randn(4,16,192,dtype=t.double)
  q,k,v=h.qkv(h.norm(inp)).reshape(4,16,3,3,64).permute(2,0,3,1,4).unbind(0)
  a=score(q,k,arch).masked_fill(h.near_mask[:16,:16],-t.inf)
  eye=h.eye[:16,:16].double()
  c=h.scale.tanh()[None,:,None,None]
  w=(1-c)*a.softmax(-1)+c*eye
  if arm=='s':assert (w<0).any()
  if arm=='c':w=w.clamp_min(0);w=w/w.sum(-1,keepdim=True)
  if arm=='b':w=(a+h.scale[None,:,None,None]*eye).softmax(-1)
  t.testing.assert_close(w.sum(-1),t.ones_like(w.sum(-1)))
  u=inp+h.out((w@v).transpose(1,2).reshape_as(inp))
  t.testing.assert_close(h(inp),u+h.ff(u),rtol=0,atol=1e-12)
  if arm=='s':
   ref_loss=(z.logsumexp(-1)-z.gather(-1,x[:,1:,None]).squeeze(-1)).mean(1)
   p=interventions(m,probe,[(x,masks(x[:,:-1],flags))],1.,ref_loss.detach().numpy())
   assert p.shape==(2,2,4)
   assert t.equal(z,logits(m,x))
  print(arch,arm,'exact local start, local reach, normalized weights and independent output passed')
d=t.randn(384,64,dtype=t.double)
t.testing.assert_close(d.norm(dim=-1),rotate(d).norm(dim=-1))
assert (rotate(d)*d).sum(-1).abs().max()<1e-12
print('Frozen removal and restoration passed. Rotation orthogonal and norm preserving.')
