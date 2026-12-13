import run as r
from run import *
t.set_num_threads(1)
t.manual_seed(432)
w=t.randint(0,20,(64,151))
a=w[:,:-1]%2==0
prev=w[:,:-1].roll(1,1);prev[:,0]=-1
fold=t.zeros(64,dtype=t.long)
r.bank=Prior([build(w.numpy(),2)],'cpu')
x=w[:,:-1]
q=distribution(r.bank,x,fold,prev,'T')
np.testing.assert_allclose(q.sum(-1).numpy(),1,atol=1e-6)
t.testing.assert_close(q,r.bank.lookup(x,fold),rtol=1e-5,atol=1e-7)
q1=distribution(r.bank,x,fold,prev,'C')
t.testing.assert_close(q1[:,0],q[:,0])
t.testing.assert_close(q,distribution(r.bank,x,fold,prev,'S'))
for arch in ['dot','radial']:
 grads={}
 for condition in ['L','C','S','T','H','off']:
  m=make(192,arch,1,'cpu')
  m.flag=t.nn.Parameter(t.zeros(192))
  probe=t.nn.Linear(192,1)
  row=backward(m,probe,[w,a,a,a,fold,prev.roll(1,0) if condition=='S' else prev],'T' if condition=='off' else condition,1024 if condition=='off' else 0)
  assert t.isfinite(row).all()
  grads[condition]={k:u.grad.clone() for k,u in m.named_parameters()}
 for k,g in grads['L'].items():
  t.testing.assert_close(grads['off'][k],g,rtol=0,atol=0)
  t.testing.assert_close(grads['H'][k],grads['T'][k] if k.startswith('vocab.') else g,atol=1e-7,rtol=1e-4)
 assert not t.equal(grads['T']['vocab.weight'],grads['S']['vocab.weight'])
 assert evaluate_arm(m,probe,[w,a,a,a],'L').shape==(2,5)
log=t.randn_like(q[:2],requires_grad=True);y=w[:2,1:]
loss=F.cross_entropy(log.flatten(0,1),y.flatten())+.1*correction(log,y,q[:2])
direct=F.cross_entropy(log.flatten(0,1),(.9*F.one_hot(y,V)+.1*q[:2]).flatten(0,1))
t.testing.assert_close(loss,direct)
t.testing.assert_close(t.autograd.grad(loss,log)[0],t.autograd.grad(direct,log)[0])
print('Teacher, sham, loss, gradient paths, exact withdrawal and both attention evaluation fixtures passed.')
