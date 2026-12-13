import numpy as np
from mixture import grid,evaluate
def inputs(v):
 return v[:,[2,1]].numpy().reshape(-1,150,2).transpose(2,0,1)
def expert(c,n):
 return (1-grid)*c[:,:,None]+grid*n[:,:,None]
def development(v):
 ll=np.log(expert(*inputs(v))).reshape(-1,3,50,11)
 return grid[ll.sum((0,2)).argmax(1)]
def causal(c,n):
 p=expert(c,n)
 post=np.ones((len(c),11))/11
 sh=np.empty_like(c)
 for j in range(150):
  sh[:,j]=post@grid
  post*=p[:,j]
  post=.98*(post/post.sum(1,keepdims=True))+.02/11
  np.testing.assert_allclose(post.sum(1),1,atol=1e-12)
 cum=np.concatenate([np.zeros_like(p[:,:1]),np.log(p).cumsum(1)],1)
 logits=cum[:,:-1]-cum[:,np.maximum(0,np.arange(150)-16)]
 roll=np.exp(logits-logits.max(2,keepdims=True))
 return sh,(roll@grid)/roll.sum(2)
def compute(c,n,dev,ref):
 own,_,w,_=evaluate(c,n)
 switch,roll=causal(c,n)
 def loss(s):return -np.log((1-s)*c+s*n)
 def other(z):
  u=z.reshape(-1,32,*z.shape[1:])
  return (u.sum(1,keepdims=True)-u).reshape(z.shape)
 avg=other(w)/31
 random=np.zeros_like(c)
 for j in range(1,32):
  donor=np.roll(w.reshape(-1,32,150),j,axis=1).reshape(c.shape)
  random+=loss(donor)/31
 mean=loss(avg)
 assert np.min(random-mean)>-1e-11
 ll=np.log(expert(c,n)).reshape(-1,3,50,11).sum(2)
 rest=other(ll)
 pool=grid[rest.sum(1).argmax(1)][:,None]
 phase=grid[rest.argmax(2)].repeat(50,axis=1)
 rows=np.stack([random,mean,own,loss(.5),loss(pool),loss(phase),loss(switch),loss(roll),loss(dev.repeat(50)[None,:]),loss(ref),avg,w,switch,roll,np.broadcast_to(pool,c.shape),phase],-1)
 return rows.reshape(-1,32,3,50,16).mean((1,3))
