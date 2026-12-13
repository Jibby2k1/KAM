import torch as t
from record import *
rng=np.random.default_rng(48603)
for b in (32,48):
 v=t.tensor(rng.random((b*4800,3)))
 q,p=record(v,t.tensor([.35,.30]))
 assert q.shape==(b,6) and p.shape==(b,150,5)
 np.testing.assert_allclose(q[:,:3],p[:,:,2:].mean(1))
 print(b,'blocks verified')
