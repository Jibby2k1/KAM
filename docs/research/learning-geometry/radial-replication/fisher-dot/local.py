import torch as t
from train import make
from compare import study
from step import pretend
from decoder import digest
t.set_num_threads(2)
for arch in ('dot','radial'):
 m=make(192,arch,123,'cpu')
 m.flag=t.nn.Parameter(t.zeros(192));m.body[0].swap_mode='I'
 p=t.nn.Linear(192,1)
 w=m.body[0].qkv.weight.detach()[192:384]
 g=t.randn(2,192,192)*.001
 patch=[]
 pred,_=pretend(w,{},g,0,.00002,t.tensor(1.),g[1],patch)
 assert t.equal(pred,patch[3][1])
 assert t.equal(patch[3][0],w*(1-.00002*.01))
 if arch=='dot':continue
 def batch(n):return t.randint(0,2046,(n,151)),t.rand(n,150)>.3
 h=digest(m.parameters())
 v=study(m,p,batch(32),[batch(8) for _ in range(5)],patch,123,1568,False)
 assert digest(m.parameters())==h
 print(v.shape,v[0,:,1,0,0])
 assert t.isfinite(v).all() and (v[0,:,1,0,0]/1e-9-1).abs().max()<.05
 assert (v[0,5,:,:,3]==0).all()
