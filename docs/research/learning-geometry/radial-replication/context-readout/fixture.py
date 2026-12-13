from context import *
from train import make
from calibration import forward
t.manual_seed(425)
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
@t.no_grad()
def test(arch):
 info=setup('cpu');rare=info[2]
 m=make(192,arch,1,'cpu');m.flag=t.nn.Parameter(t.randn(192))
 probe=t.nn.Linear(192,1)
 w=t.randint(2046,(32,151))
 u=states(m,w,info,1.)
 heads=learn(*[collect(m,t.randint(2046,(32,151)),info,1.) for _ in range(3)],{})
 pred=summary(u,heads)
 z=forward(m,probe,w,masks(w[:,:-1],info[0]))[1].flatten(0,1).double()
 y=w[:,1:].flatten()
 for j,(arm,(h,b)) in enumerate(heads.items()):
  logits=z+rare.double()*(b+shift(u,arm,h).clamp(-15,15))[:,None]
  t.testing.assert_close(pred[:,j,2],F.cross_entropy(logits,y,reduction='none'),atol=2e-6,rtol=0)
  assert t.equal(pred[:,j,3],(logits.argmax(1)==y).double())
  t.testing.assert_close(pred[:,j,8],logits.softmax(1)[:,rare].sum(1))
 tail=summary(states(m,w,info,1.,True),heads)
 t.testing.assert_close(tail,pred[149::150],atol=2e-5,rtol=1e-5)
 print(arch,'all seven heads, direct softmax, top-1 and rolling suffix pass')
test('dot');test('radial')
with t.no_grad():
 w=t.randint(2046,(64,151))
 m=make(192,'dot',412,'cpu');m.flag=t.nn.Parameter(t.randn(192))
 info=setup('cpu')
 heads=learn(*[collect(m,t.randint(2046,(16,151)),info,1.) for _ in range(3)],{})
 for k in (32,64):
  q=panel(m,w.flatten(),np.full(64,151),info,1.,heads,k)
  assert q.shape==(2,7,12)
  if k==64:np.testing.assert_allclose(q,ref,atol=1e-4,rtol=0)
  ref=q
 print('Matched 32 and 64 prefix group reduction')
