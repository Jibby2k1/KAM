import torch as t
from functional import *
from train import make
from decoder import digest
from step import pretend
t.set_num_threads(1)
t.manual_seed(10)
m=make(192,'radial',123,'cpu')
m.flag=t.nn.Parameter(t.zeros(192))
m.body[0].swap_mode='I'
p=t.nn.Linear(192,1)
w=t.randint(0,2046,(16,18))
a=t.rand(16,17)>.3
k=m.body[0].qkv.weight.detach()[192:384]
g=t.randn((2,192,192))*.01
patch=[]
expected,_=pretend(k,{},g,0,.001,t.tensor(1.),g[0],patch)
assert t.equal(expected,patch[0][0])
before=digest(m.parameters())
out=observe_step(m,p,(w,a),patch,33,1568)
assert before==digest(m.parameters())
assert out.shape==(7,3) and t.isfinite(out).all() and (out[:,:2]>0).all()
assert (out[:,0]/out[:,1]-1).abs().max()<.001
assert t.equal(signs(33,1568,'cpu').reshape(4,3,64).sum(-1),t.zeros(4,3))
x,y=t.randn(2,16,17,50,dtype=t.double)
target=w[:,1:]%50
v=contrast(x,y,x.softmax(-1),target)
lx=x.log_softmax(-1);ly=y.log_softmax(-1)
kl=.5*((lx.exp()*(lx-ly)).sum(-1)+(ly.exp()*(ly-lx)).sum(-1)).mean()
loss=lambda z:t.nn.functional.cross_entropy(z.flatten(0,1),target.flatten())
t.testing.assert_close(v[0],kl)
t.testing.assert_close(v[2],loss(y)-loss(x))
print('KL, NLL sign, midpoint approximation, candidate replay, sign balance and model restore passed')
