from train import *
for seed in range(5):
 t.manual_seed(seed)
 q,k=[t.randn(2,3,7,64,dtype=t.double,requires_grad=True) for _ in range(2)]
 x=score(q,k,'radial');y=score(q,k,'radial',True)
 assert t.equal(x,y)
 g=t.randn_like(x).tril()
 a,b=t.autograd.grad(x,[q,k],g);c,d=t.autograd.grad(y,[q,k],g)
 assert t.equal(a,c)
 t.testing.assert_close(b-d,-g.sum(-2)[...,None]*k/8,atol=1e-13,rtol=0)
 assert not t.equal(b,d)
print('5 gradient fixtures passed: forward and query gradients identical; isolated key derivative matches closed form.')
