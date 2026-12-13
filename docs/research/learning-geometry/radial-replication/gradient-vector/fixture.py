from train import *
from types import SimpleNamespace
t.set_num_threads(1)
for seed in range(5):
 t.manual_seed(seed)
 q,k=[t.randn(2,3,11,64,dtype=t.float64,requires_grad=True) for _ in range(2)]
 coef=t.randn(2,3,11,11,dtype=t.float64).tril()
 raw=score(q,k,'radial')
 dq,y=t.autograd.grad(raw,[q,k],coef)
 x=coef.transpose(-1,-2)@q.detach()/8
 u=F.normalize(k.detach(),dim=-1)
 check=lambda a,b:t.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
 check(y,x-coef.sum(-2)[...,None]*k.detach()/8)
 check(y-(y*u).sum(-1,keepdim=True)*u,x-(x*u).sum(-1,keepdim=True)*u)
 for mode in 'IDMR':
  a,b=[v.detach().clone().requires_grad_() for v in [q,k]]
  ob=SimpleNamespace(swap_mode=mode)
  z=score(a,b,'radial',False,ob)
  assert t.equal(raw,z)
  da,db=t.autograd.grad(z,[a,b],coef)
  assert t.equal(da,dq)
  check(db.norm(dim=-1),(x if mode=='D' else y).norm(dim=-1))
  if mode=='I':assert t.equal(db,y)
  if mode=='R':check((db*u).sum(-1),-(y*u).sum(-1))
  if mode in 'DM':check(F.normalize(db,dim=-1),F.normalize(x if mode=='M' else y,dim=-1))
  for v,w,r in [(0*x,y,k),(x,0*y,k),(x,y,0*k),(0*x,0*y,k)]:
   g,info=swap(v,w,r,mode)
   assert t.isfinite(g).all() and t.isfinite(info).all()
   check(g.norm(dim=-1),(v if mode=='D' else w).norm(dim=-1))
for mode in ['plain','I','D','M','R']:
 m=make(192,'radial',23,'cpu')
 if mode!='plain':m.body[0].swap_mode=mode
 w=t.randint(0,2046,(3,14))
 z=m(w)[0];z.square().mean().backward()
 g=m.body[0].qkv.weight.grad
 if mode=='plain':ref=z.detach();grad=g.clone()
 else:
  assert t.equal(ref,z) and t.equal(g,grad)==(mode=='I')
  assert t.equal(g[:192],grad[:192]) and t.equal(g[384:],grad[384:])
print('All five analytic fixtures, zero cases and block hook controls passed.')
