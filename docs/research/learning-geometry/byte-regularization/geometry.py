import numpy as np
rng=np.random.default_rng(46542)
for _ in range(1000):
 p=rng.dirichlet(np.ones(8));y=np.eye(8)[0]
 b=p[:3].sum()
 q=p.copy();q[3:]=0;q/=b
 g=p-q;r=q-y
 assert np.allclose((g*r/p).sum(),0)
 assert np.allclose((g*g/p).sum(),1/b-1)
 assert np.allclose((r*r/p).sum(),1/p[0]-1/b)
 if _==0:
  print('orthogonal metric',g@(r/p),'Euclidean',g@r)
print('1000 checks passed')
