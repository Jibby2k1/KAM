from run import *
from copy import deepcopy
t.set_num_threads(1)
for arch in ['dot','radial']:
 for arm in 'BFSTRE':
  m=make(192,arch,46101,'cpu')
  if arm in 'FS':m.flag=t.nn.Parameter(t.randn(192))
  p=t.nn.Linear(192,1);copy=deepcopy(m)
  w=t.randint(2046,(4,13));a=t.rand(4,12)>.6;a[:,0]=False
  s=a.roll(1,0);e=w[:,:-1]>1000
  mark=inp(a,s,arm)
  z=pooled(copy,w[:,:-1],a.long()*2,5,mark)
  ce=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
  r=backward(m,p,[w,a,s,e],arm)
  t.testing.assert_close(ce,r[0],rtol=0,atol=0)
  if arm in 'TRE':
   h=first(copy,w[:,:-1],a,None)
   ce=F.cross_entropy(last(copy,h).flatten(0,1),w[:,1:].flatten())
   bce=F.binary_cross_entropy_with_logits(p(h).squeeze(-1),target(a,s,e,arm).float())
   G,V=[t.autograd.grad(q,h,retain_graph=True)[0] for q in (ce,bce)]
   ce=ce+(.1*G.norm()/V.norm())*bce
  ce.backward()
  for i,j in zip(m.parameters(),copy.parameters()):t.testing.assert_close(i.grad,j.grad,rtol=1e-4,atol=1e-7)
  print(arch,arm,'values and gradients match')
