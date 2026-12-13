from reference import V,fit,prepare,solve
import numpy as np
rng=np.random.default_rng(15012)
w=rng.integers(0,12,(55,12)); x=rng.integers(0,17,(24,16))
x[0,:12]=w[0]
x[1,:]=2045
model=fit(w)
fn,ranks=prepare(x,model)
pi=np.bincount(w[:,1:].ravel(),minlength=V)+.5
pi/=pi.sum()
p=[]
for row in x:
 for i in range(1,len(row)):
  q=pi
  for n in range(1,min(i,2)+1):
   u=np.lib.stride_tricks.sliding_window_view(w,n+1,axis=1)
   mask=(u[:,:,:n]==row[i-n:i]).all(-1)
   if mask.any():
    counts=np.bincount(u[:,:,n][mask],minlength=V)
    z=2*np.count_nonzero(counts)
    q=(counts+z*q)/(counts.sum()+z)
  p.append(q)
p=np.stack(p)
z=np.log(p)
y=x[:,1:].ravel(); ix=np.arange(len(y))
def cost(beta):
 v=np.exp(beta*z)
 q=v/v.sum(1,keepdims=True)
 return -np.log(q[ix,y]),((q*z).sum(1)-z[ix,y]).mean()
for b in (.5,1.,1.75,2.):
 f,g=fn(b);raw,grad=cost(b)
 np.testing.assert_allclose(f.ravel(),raw,atol=1e-12,rtol=0)
 assert abs(g-grad)<1e-12
assert solve(fn)==solve(cost)
ordered=np.argsort(-p,axis=1,kind='stable')
rank=np.argmax(ordered==y[:,None],axis=1)+1
np.testing.assert_array_equal(np.sort(rank),np.sort(ranks()))
print('Independent dense replay passed loss, derivatives, fitted inverse temperature and ranks for all 360 synthetic targets.')
