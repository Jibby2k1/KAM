import math
import numpy as np
def rates(g):
 n=np.arange(1,g.shape[1])
 return (np.cumsum(g[:,:-1],axis=1)+.5)/(n+1)
def losses(g):
 p=rates(g)
 return np.where(g[:,1:],-np.log(p),-np.log1p(-p)).mean(1)
def lb(a,b):return math.lgamma(a)+math.lgamma(b)-math.lgamma(a+b)
def check(g):
 for k in [1,50,101,150]:
  h=g.copy();h[:,k:]=~h[:,k:]
  np.testing.assert_array_equal(rates(g)[:,:k],rates(h)[:,:k])
 expected=np.array([(lb(.5+int(a[0]),1.5-int(a[0]))-lb(.5+sum(a),.5+len(a)-sum(a)))/(len(a)-1) for a in g])
 np.testing.assert_allclose(losses(g),expected,atol=1e-12)
if __name__=='__main__':
 g=np.random.default_rng(2026).random((50,151))<.1
 check(np.vstack([g,g*False,g|True]))
 print('Causal probabilities and beta identity verified')
