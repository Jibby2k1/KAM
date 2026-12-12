"""Independent score checks using torch, and finite orbit calculation."""
import numpy as np,torch as t,math
from rings import panels_for,steps
t.set_num_threads(1)
t.set_default_dtype(t.float64)
d=np.load('fits.npz');ev=np.load('eval.npz');m=np.load('mechanism.npz')
def torch_path(seed,arm):
 x=t.tensor(d['X'][seed]);y=t.tensor(d['y'][seed])
 w=t.tensor(d['path'][0,0,0,seed],requires_grad=True)
 opt=t.optim.Adam([w],lr=.05)
 for j in range(129):
  if j in steps:np.testing.assert_allclose(w.detach(),d['path'][steps.index(j),arm,0,seed],atol=1e-10)
  if j==128:break
  opt.zero_grad()
  z=x@w
  loss=t.nn.functional.binary_cross_entropy_with_logits(z,y);loss.backward()
  with t.no_grad():
   if arm==1:opt.step()
   if arm==3:w-=.48*t.linalg.solve(x.T@x,x.T@(z.sigmoid()-y))
   if arm==4:
    J=x.T@t.diag(z.sigmoid()*(-z).sigmoid()+.02)@x
    w-=.12*t.linalg.solve(J,w.grad*len(x))
for seed in [0,31,127]:
 for a in [1,3,4]:torch_path(seed,a)
print('Torch trajectory replay passed')
for k,(x,w) in enumerate(panels_for(d['axis'])):
 X=t.tensor(x)
 W=t.tensor(w)
 p=(X[...,3]*math.log(9)).sigmoid()
 for a in [0,1,2,3,4]:
  B=t.tensor(d['path'][5,a,0])
  z=t.einsum('sij,sj->si',X,B)
  f=t.nn.functional.binary_cross_entropy_with_logits(z,p,reduction='none')
  np.testing.assert_allclose((W*f).sum(1),ev['metric'][k,5,a,0,:,0],atol=1e-12)
  c=X[...,0]*B[:,0,None]+X[...,3]*B[:,3,None]
  if k in [0,1]:
   orbit=sum(z.reshape(-1,2,256).roll(shift,-1) for shift in (0,64,128,192))/4
   t.testing.assert_close(orbit.flatten(1),c,atol=1e-12,rtol=0)
  ce=t.nn.functional.binary_cross_entropy_with_logits(c,p,reduction='none')
  kl=t.distributions.kl_divergence(t.distributions.Bernoulli(logits=c),t.distributions.Bernoulli(logits=z))
  drift=(c.sigmoid()-p)*(z-c)
  t.testing.assert_close(f-ce,kl+drift,atol=1e-12,rtol=0)
  if k in [0,1]:assert abs((W*drift).sum(1)).max()<1e-12
  if a in [3,4]:
   val=t.stack([(W*val).sum(1) for val in [f,ce,kl,drift]])
   print(k,a,'raw, radial, KL, remainder',np.round(val.mean(1).numpy(),6))
   if k<3:np.testing.assert_allclose(val[:2],m['sample'+str(k)+'32'][:2,a-3],atol=1e-12)
print('All expected-loss and KL checks passed')
