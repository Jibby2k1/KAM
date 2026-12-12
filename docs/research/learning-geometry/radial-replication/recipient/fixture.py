from scale import *
t.manual_seed(241);t.set_num_threads(1)
q,k=[t.randn(5,3,17,64,dtype=t.float64,requires_grad=True) for _ in range(2)]
w=t.randn(5,3,17,17,dtype=t.float64).tril()
def deriv(a,j):
 z=score(q,k,a,j)
 return z.detach(),*t.autograd.grad((z*w).sum(),[q,k])
z,dq,base=deriv('detach',0)
for j in [0,13,77,1023]:
 for a in ['radial',*arms[4:]]:
  y,u,v=deriv(a,j)
  assert t.equal(z,y) and t.equal(dq,u)
  g=-w.sum(-2)/8
  l=k.norm(dim=-1)
  if a in arms[5:]:
   dim=0 if a=='across' else 2
   r=1+(37*j+13)%(g.shape[dim]-1)
   g=g.roll(r,dim) if a=='raw' else (g*l).roll(r,dim)/l
  t.testing.assert_close(v-base,g[...,None]*k,atol=1e-13,rtol=1e-13)
  if a!='raw':t.testing.assert_close((v-base).norm(),(w.sum(-2)*l/8).norm())
print('20 backward fixtures matched')
for arm in arms:
 m=make(192,arm,19101,'cpu')
 z=m(t.arange(60).reshape(2,30))[0]
 z.square().mean().backward()
 if arm=='radial':ref=z;grad=t.cat([p.grad.flatten() for p in m.parameters()])
 if arm in arms[2:]:
  assert t.equal(z,ref)
  assert t.equal(grad,t.cat([p.grad.flatten() for p in m.parameters()]))==(arm=='identity')
print('CPU sham identical, all interventions change gradients')
