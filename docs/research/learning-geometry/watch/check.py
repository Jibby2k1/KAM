import numpy as np
from hybrid import fit
rng=np.random.default_rng(1906)
x=rng.integers(0,5,(400,9))
z=rng.normal(size=(len(x),5));y=(z+rng.normal(size=z.shape)).argmax(1)
users=np.repeat([1,2],200)
for depth,a in [(1,0),(2,32),(4,128)]:
 mod=fit(x,z,y,users,setting=(depth,a))
 shifted=z+rng.normal(size=(5,5))[x[:,-1]]
 other=fit(x,shifted,y,users,setting=(depth,a))
 lp=mod.predict_log_proba(x,z)
 np.testing.assert_allclose(np.exp(lp).sum(1),1,atol=1e-12)
 np.testing.assert_allclose(lp,other.predict_log_proba(x,shifted),atol=1e-10)
 for j in range(80):
  q=np.full(5,.2)
  for k in range(1,depth+1):
   ids=(x[:,-k:]==x[j,-k:]).all(1)
   c=np.bincount(y[ids],minlength=5)
   q=(c+.5)/(ids.sum()+2.5) if k==1 else (c+a*q)/(ids.sum()+a)
  v=np.exp(mod.scale*(z[j]-z[x[:,-1]==x[j,-1]].mean(0)))*q
  np.testing.assert_allclose(v/v.sum(),np.exp(lp[j]),rtol=1e-12)
print("240 direct conditional forecasts matched. Normalization and offset invariance passed.")
