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
from tap import fields,tap
f=lambda u:t.tensor(u,dtype=t.float32).reshape(1,1,-1,2)
x=f([[1,1],[1,0],[1,0],[1,0]])
y=f([[-1,1],[-2,0],[0,0],[1e-30,0]])
k=f([[1,0]]*4)
v=tap(x,y,k,t.eye(4)[None],t.ones(1,1,4))
r=dict(zip(fields,v[0].tolist()))
print(r)
assert (r['turn'],r['obtuse'],r['y_zero'],r['y_zero32'],r['opposite'])==(2,1,1,2,2)
assert r['xx']==5 and r['xy']==-2 and r['yy']==6 and r['sign']==3
