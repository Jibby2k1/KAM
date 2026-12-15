import numpy as np
from scipy.special import log_softmax
rng=np.random.default_rng(6158)
for n in (1,2,13,2046):
 x=rng.normal(size=(128,n));t=rng.normal(size=(128,n))
 for a,b in [(0.,1.),(16.,.25),(.004,2.),(1.,1.)]:
  p=log_softmax(t,axis=1);q=log_softmax(a*x,axis=1);r=log_softmax(b*x,axis=1)
  exp=lambda z:(np.exp(p)*z).sum(1,keepdims=True)
  fit=exp(p-r)-exp(p-q)
  align=(a-b)*(x-exp(x))
  np.testing.assert_allclose(q-r,fit+align,atol=1e-12,rtol=0)
  assert abs(exp(align)).max()<1e-12
  assert ((q-r<0)==(fit+align<0)).all() or n==1
 print(n,'all token identities')
print(log_softmax(np.array([0.,2.]))-log_softmax(np.array([0.,1.])))
