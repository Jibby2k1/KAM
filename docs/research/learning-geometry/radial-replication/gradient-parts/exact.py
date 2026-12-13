from itertools import permutations
import numpy as np
rng=np.random.default_rng(49132)
for n in [3,4,5]:
 for attempt in range(10):
  h=rng.normal(size=(n,2,4))
  h[:,:,-1]=1
  y=np.eye(5)[rng.integers(0,5,(n,2))]
  p=rng.random(size=y.shape);p/=p.sum(-1,keepdims=True)
  def cross(u,v):return np.einsum('bsi,bsj->ij',u,v)/(n*2)
  M=(y.mean(0)-p.mean(0)).T@h.mean(0)/2
  Y=cross(y,h-h.mean(0));Q=cross(p,h-h.mean(0))
  np.testing.assert_allclose(cross(y-p,h),M+Y-Q,atol=1e-12)
  vals=[cross(y[list(k)]-p,h) for k in permutations(range(n))]
  np.testing.assert_allclose(np.mean(vals,axis=0),M-Q,atol=1e-12)
  def norm(a):return a/np.linalg.norm(a)
  assert np.linalg.norm(norm(M-Q)-np.mean(list(map(norm,vals)),axis=0))>1e-5
print('30 exhaustive pairing fixtures passed, including order of normalization.')
