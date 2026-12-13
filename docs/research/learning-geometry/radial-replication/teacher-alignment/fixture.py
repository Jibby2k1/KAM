from run import *
import run as r
t.manual_seed(10)
t.set_num_threads(1)
w=t.randint(0,40,(8,151))
a=w[:,:-1]%2==1
fold=t.arange(8)%4
p=w.roll(1,0)[:,:-1]
r.bank=Prior([build(w[fold!=i].numpy(),2) for i in range(4)],'cpu')
r.bank.freq=t.tensor(marginal(w.numpy(),fold.numpy()))
y=w[:,1:]
for arm in 'CUGP':
 q=distribution(r.bank,w[:,:-1],fold,p,arm)
 t.testing.assert_close(q.sum(-1),t.ones_like(q[...,0]))
 z=t.randn_like(q,requires_grad=True)
 l=F.cross_entropy(z.flatten(0,1),y.flatten())+.1*correction(z,y,q)
 d=F.cross_entropy(z.flatten(0,1),(.9*F.one_hot(y,V)+.1*q).flatten(0,1))
 t.testing.assert_close(l,d)
 t.testing.assert_close(t.autograd.grad(l,z)[0],t.autograd.grad(d,z)[0])
for arch in ['dot','radial']:
 grads=[]
 for arm in 'LCUGP':
  m=make(192,arch,1,'cpu')
  m.flag=t.nn.Parameter(t.zeros(192))
  probe=t.nn.Linear(192,1)
  row=backward(m,probe,[w,a,a,a,fold,p],arm,1024)
  grads.append(t.cat([u.grad.flatten() for u in m.parameters()]))
 for g in grads:t.testing.assert_close(g,grads[0],rtol=0,atol=0)
print('All teacher losses and gradients agree with explicit targets. Hard withdrawal identical.')
