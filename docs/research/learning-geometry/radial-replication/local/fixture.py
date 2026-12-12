from pieces import *
from train import *
t.set_num_threads(2)
flags=table()
x=t.tensor(next(sources())[1][:8,:-1],dtype=t.long)
l=t.tensor(lengths(x.numpy(),flags),dtype=t.long)
for arm in ('dot','radial'):
 m=make(192,arm,31501,'cpu')
 for mode in (1,3,4,5,6,7):
  z=pooled(m,x,l,mode)
  assert t.isfinite(z).all()
  if mode:
   e=m.embed(x).detach()
   r=e.clone()
   for i,row in enumerate(l.tolist()):
    for j,n in enumerate(row):
     if mode in (3,4):n=min(j+1,mode-1)
     if mode==5:n=min(2,n)
     if mode==7 and n:
      r[i,j]=e[i,j].roll((n-1)*38)
      continue
     if n:
      for k in range(1,n):
       pos=j-k-(n-1 if mode==2 else 0)
       assert 0<=pos<j
       r[i,j]+=e[i,pos].roll(38 if mode==6 else 38*k)
      r[i,j]/=math.sqrt(n)
   t.testing.assert_close(z,m.vocab(m.body(r+m.pos[:150])),atol=2e-5,rtol=1e-5)
  for j in [4,37,83,121]:
   y=x.clone();y[:,j:]=0
   l2=t.tensor(lengths(y.numpy(),flags),dtype=t.long)
   t.testing.assert_close(z[:,:j],pooled(m,y,l2,mode)[:,:j],atol=0,rtol=0)
  m.zero_grad();z.square().mean().backward()
  assert all(t.isfinite(p.grad).all() for p in m.parameters())
 print(arm,'CPU pooling, controls, future perturbation and gradient checks passed')
