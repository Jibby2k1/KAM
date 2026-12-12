import torch as t
t.set_num_threads(1)
t.set_default_dtype(t.float64)
for seed in [1,2,3]:
 t.manual_seed(seed)
 w=t.randn(2,8,9,requires_grad=True)
 x=t.randn(16,9)
 x[:,-1]=1
 y=t.arange(16).roll(1)
 theta=t.zeros((),requires_grad=True)
 def loss(q,k):return t.nn.functional.cross_entropy((q@k.T-.5*k.square().sum(1))/8**.5,y)
 q,k=x@w.transpose(1,2)
 L=t.nn.functional.cross_entropy((q@k.T-.5*theta.exp()*k.square().sum(1))/8**.5,y)
 sign=t.tensor([-1.,1.])[:,None,None]
 q1,k1=x@(w*(sign*theta/2).exp()).transpose(1,2)
 M=loss(q1,k1)
 G,h=t.autograd.grad(L,(w,theta))
 D,e=t.autograd.grad(M,(w,theta))
 t.testing.assert_close(G,D)
 t.testing.assert_close(h,e)
 u=w.detach()*sign/2
 t.testing.assert_close(h,(G*u).sum())
 errors=[]
 for eta in [1e-3,5e-4,2.5e-4,1.25e-4]:
  after=(w-eta*G)*(-sign*eta*h/2).exp()
  prediction=w-eta*(G+u*(G*u).sum())
  errors.append((after-prediction).detach().norm().item())
 ratios=[a/b for a,b in zip(errors,errors[1:])]
 assert all(3.95<r<4.05 for r in ratios)
 print(seed,errors,ratios)
