"""Synthetic fixture for local KL sensitivity. No model input or outcome data."""
import numpy as np
rng=np.random.default_rng(48101)
def lsm(x):
 y=x-x.max()
 return y-np.log(np.exp(y).sum())
def variance(p,v):return p@((v-p@v)**2)
def make(w,z):
 def loss(h):
  l=w@np.tanh(h)
  return lsm(l)
 p=np.exp(loss(z))
 j=w*(1-np.tanh(z)**2)
 def curvature(u,step):
  return p@(2*loss(z)-loss(z+step*u)-loss(z-step*u))/step**2
 return p,j,curvature
errors=[]
for _ in range(100):
 w=rng.normal(size=(83,16))/4
 z=rng.normal(size=16)
 p,j,k=make(w,z)
 u=rng.normal(size=16);u/=np.linalg.norm(u)
 v=j@u
 f=variance(p,v)
 np.testing.assert_allclose(f,u@j.T@(np.diag(p)-np.outer(p,p))@j@u,atol=1e-14)
 assert variance(p,np.ones_like(p))<1e-26
 np.testing.assert_allclose(f,variance(p,v+10),atol=1e-14)
 errors.append(abs(f-k(u,.001)))
 # A linear change of coordinates sends displacements and gradients different ways.
 a=np.eye(16)+.05*rng.normal(size=(16,16))
 g=rng.normal(size=16)
 np.testing.assert_allclose(np.linalg.solve(a.T,g)@(a@u),g@u,atol=1e-13)
 np.testing.assert_allclose(variance(p,(j@np.linalg.inv(a))@(a@u)),f,atol=1e-13)
assert max(errors)<1e-6
print('100 nonlinear maps passed. Maximum absolute error of symmetric KL curvature',max(errors))
# For fixed probability at zero and identical Fisher curvature, opposite directions
# have opposite effects on the NLL of the same observed class.
for s in [-1,1]:
 v=np.array([s,-s],float)
 print('variance',variance(np.array([.5,.5]),v),'target 0 NLL change',-lsm(.01*v)[0]-np.log(2))
