from scale import *
t.set_num_threads(1)
for width in (96,192):
 n=width//3
 t.manual_seed(31)
 q,k=[t.randn(2,3,17,n,dtype=t.double,requires_grad=True) for _ in range(2)]
 a,b=[score(q,k,m) for m in ['radial','detach']]
 assert t.equal(a,b)
 h=t.randn_like(a)
 dq,dk=t.autograd.grad(a,(q,k),h)
 eq,ek=t.autograd.grad(b,(q,k),h)
 assert t.equal(dq,eq)
 t.testing.assert_close(dk-ek,-k*h.sum(-2).unsqueeze(-1)/math.sqrt(n),rtol=1e-12,atol=1e-13)
 init=[]
 for arm in arms:
  m=make(width,arm,18001,'cpu')
  x=t.arange(150).reshape(3,50)
  z=m(x)[0]
  x[:,22:]+=1
  assert t.equal(z[:,:22],m(x)[0][:,:22])
  init.append(z)
 assert t.equal(init[1],init[2])
 print(width,sum(p.numel() for p in m.parameters()),'causal, derivative and initial equivalence passed')
