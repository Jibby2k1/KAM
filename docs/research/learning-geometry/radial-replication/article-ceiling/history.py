import numpy as np
from mixture import evaluate,grid
def arrange(c,n,idx):
 order=np.random.default_rng([48606,idx]).permutation(len(c))
 return [x[order].reshape(-1,64,150) for x in (c,n)]
def compare(c,n,ref):
 num=len(c)
 _,_,shares,_=evaluate(c.reshape(-1,150),n.reshape(-1,150))
 w=shares.reshape(num,64,150)
 p=w[:,:32].mean(1,keepdims=True)
 own=w[:,32:]
 u,v=c[:,:32],n[:,:32]
 ll=np.log((1-grid)*u[...,None]+grid*v[...,None]).reshape(num,32,3,50,11).sum((1,3))
 pooled=grid[ll.sum(1).argmax(1)][:,None,None]
 phased=grid[ll.argmax(2)].repeat(50,axis=1)[:,None,:]
 test=c[:,32:];net=n[:,32:]
 def prob(s):return (1-s)*test+s*net
 def loss(s):return -np.log(prob(s))
 r=prob(own)/prob(p)-1
 partial=.75*p+.25*own
 sham=.75*p+.25*w[:,:32]
 z=np.log1p(.25*r)
 np.testing.assert_allclose(z,loss(p)-loss(partial),rtol=0,atol=1e-12)
 penalty=.25*r-z
 assert penalty.min()>=-1e-12 and np.all(z>=.25*r-.125*r*r-1e-11)
 a=np.stack([loss(p),loss(own),loss(.5),loss(pooled),loss(phased),loss(partial),loss(sham),loss(ref),r,penalty,r*r],-1)
 return a.mean((1,2)),np.stack([p[:,0],own.mean(1),phased[:,0]],-1)
