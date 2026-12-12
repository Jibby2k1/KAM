from pathlib import Path
import torch as t,numpy as np,json
t.set_num_threads(1)
t.set_default_dtype(t.float64)
rng=np.random.default_rng(14001)
arms=['conditional','product','temperature','shuffle','centered','cubic']
batches=['balanced','occasional','sampled']
starts=['zero','random']
X=t.tensor([-1.,0.,0.,1.])
def pred(w,x,r):
 q=w[...,0,None]+x*w[...,1,None]
 a=w[...,2,None];b=w[...,3,None]
 z=a+b*x
 s=t.stack([z[0],z[1]*x,z[2],z[3]*r,a[4]*(2*x*x-1)+b[4]*x,a[5]**3*(2*x*x-1)+b[5]*x])
 h=s/(4*(1+s.abs()))
 return t.stack([q[i]-h[i] if i!=2 else q[i]*(1+2*h[i]) for i in range(6)])
def loss(p,x):return t.nn.functional.softplus(-(2*x*x-1)*p)
def check():
 w=t.zeros(6,4,requires_grad=True)
 p=pred(w,X,X.roll(1))
 g=t.autograd.grad(loss(p,X).mean(1).sum(),w)[0]
 t.testing.assert_close(g[[0,2,5]],t.zeros(3,4),atol=0,rtol=0)
 assert g[1,3]==1/16 and g[4,2]==1/8
 J=t.autograd.functional.jacobian(lambda w:pred(w,X,X.roll(1)),w)
 mats=[]
 for i in range(6):
  a=J[i,:,i,2:]
  mats.append(a.T@a/4)
 assert t.equal(mats[0],mats[4])
 print('zero gradients',g.tolist())
check()
w=t.zeros(6,3,2,64,4)
w[:,:,1,:,:2]=t.tensor(rng.normal(0,.05,(64,2)))
w.requires_grad_()
opt=t.optim.Adam([w],lr=.02)
hist={}
for j in range(1025):
 if j in [0,1,8,32,128,256,512,1024]:
  with t.no_grad():
   x=X.repeat_interleave(4)
   p=pred(w,x,X.repeat(4))
   if j==0:assert t.equal(p,p[0:1].expand_as(p))
   minimum=(p*(2*x*x-1)).amin(-1)
   value=loss(p,x).mean(-1)
   hist[j]=dict(loss=value.tolist(),margin=minimum.tolist())
 if j==1024:break
 x=rng.integers(0,4,(64,32))
 balanced=np.tile(np.arange(4),(64,8))
 ids=np.stack([balanced,x if j%16==0 else balanced,x])
 perm=rng.random((64,32)).argsort(1)
 mixed=np.take_along_axis(ids,perm[None],axis=2)
 x=X[ids][:,None];r=X[mixed][:,None]
 v=loss(pred(w,x,r),x).mean(-1)
 opt.zero_grad();v.sum().backward();opt.step()
assert t.isfinite(w).all()
assert t.equal(w[5,:,:,:,2],t.zeros_like(w[5,:,:,:,2]))
out=dict(arms=arms,batches=batches,starts=starts,history=hist)
Path('scores.json').write_text(json.dumps(out,allow_nan=False))
